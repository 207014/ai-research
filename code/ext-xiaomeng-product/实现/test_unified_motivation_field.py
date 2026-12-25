"""
测试 UnifiedMotivationField (统一动机场)

验证动机场的涌现行为
"""

import pytest
from unified_motivation_field import (
    UnifiedMotivationField,
    MotivationGradient,
)
import math


@pytest.fixture
def field():
    """创建动机场"""
    return UnifiedMotivationField()


def test_compute_gradient_basic(field):
    """测试基本梯度计算"""
    state = {
        "recent_prediction_error": 0.5,
        "novelty": 0.8,
        "capability_level": 0.5,
        "recent_success_rate": 0.6,
        "recent_growth_rate": 0.1,
    }
    
    gradient = field.compute_gradient(state)
    
    assert isinstance(gradient, MotivationGradient)
    assert 0 <= gradient.exploration_component <= 1
    assert 0 <= gradient.exploitation_component <= 1
    assert 0 <= gradient.expansion_component <= 1
    assert gradient.dominant_dimension in ["exploration", "exploitation", "expansion"]


def test_exploration_dominance(field):
    """测试探索主导场景"""
    state = {
        "recent_prediction_error": 0.9,  # 高预测误差
        "novelty": 0.9,                   # 高新奇度
        "capability_level": 0.3,          # 低能力
        "recent_success_rate": 0.3,
        "recent_growth_rate": 0.0,
    }
    
    gradient = field.compute_gradient(state)
    
    # 应该探索主导
    assert gradient.dominant_dimension == "exploration"
    assert gradient.exploration_component > gradient.exploitation_component


def test_exploitation_dominance(field):
    """测试利用主导场景"""
    state = {
        "recent_prediction_error": 0.1,  # 低预测误差
        "novelty": 0.2,                   # 低新奇度
        "capability_level": 0.75,         # 中等能力（接近掌握）
        "recent_success_rate": 0.8,       # 高成功率
        "recent_growth_rate": 0.05,
    }
    
    gradient = field.compute_gradient(state)
    
    # 应该利用主导
    assert gradient.dominant_dimension == "exploitation"
    assert gradient.exploitation_component > gradient.exploration_component


def test_expansion_dominance(field):
    """测试扩张主导场景"""
    state = {
        "recent_prediction_error": 0.3,
        "novelty": 0.5,
        "capability_level": 0.8,          # 接近边界
        "recent_success_rate": 0.7,
        "recent_growth_rate": 0.2,        # 高成长率
    }
    
    gradient = field.compute_gradient(state)
    
    # 应该扩张主导
    assert gradient.dominant_dimension == "expansion"


def test_exploitation_potential_curve(field):
    """测试利用势能的曲线特性"""
    # 能力从低到高
    capabilities = [0.4, 0.6, 0.75, 0.85, 0.95]
    potentials = []
    
    for cap in capabilities:
        state = {
            "capability_level": cap,
            "recent_success_rate": 0.7,
            "recent_prediction_error": 0.2,
            "novelty": 0.5,
            "recent_growth_rate": 0.1,
        }
        potential = field._compute_exploitation_potential(state)
        potentials.append(potential)
    
    # 应该在中间区域（0.75附近）最高
    max_idx = potentials.index(max(potentials))
    assert max_idx in [1, 2, 3]  # 在中间三个之一


def test_normalization(field):
    """测试梯度归一化"""
    state = {
        "recent_prediction_error": 0.5,
        "novelty": 0.5,
        "capability_level": 0.5,
        "recent_success_rate": 0.5,
        "recent_growth_rate": 0.1,
    }
    
    gradient = field.compute_gradient(state)
    
    # 三个分量之和应该接近1（归一化）
    total = (
        gradient.exploration_component +
        gradient.exploitation_component +
        gradient.expansion_component
    )
    assert abs(total - 1.0) < 0.01


def test_field_emergence(field):
    """测试动机场的涌现行为"""
    # 从低能力到高能力的状态序列
    states = [
        {"capability_level": 0.2, "recent_success_rate": 0.3, "recent_prediction_error": 0.7, "novelty": 0.9, "recent_growth_rate": 0.0},
        {"capability_level": 0.5, "recent_success_rate": 0.5, "recent_prediction_error": 0.4, "novelty": 0.6, "recent_growth_rate": 0.1},
        {"capability_level": 0.75, "recent_success_rate": 0.7, "recent_prediction_error": 0.2, "novelty": 0.3, "recent_growth_rate": 0.15},
        {"capability_level": 0.9, "recent_success_rate": 0.85, "recent_prediction_error": 0.1, "novelty": 0.1, "recent_growth_rate": 0.05},
    ]
    
    gradients = [field.compute_gradient(s) for s in states]
    
    # 低能力时应该探索主导
    assert gradients[0].dominant_dimension == "exploration"
    
    # 中等能力时应该利用或扩张主导
    assert gradients[2].dominant_dimension in ["exploitation", "expansion"]


def test_adjust_field_parameters(field):
    """测试场参数调整"""
    original_params = field.get_field_parameters()
    
    field.adjust_field_parameters({
        "exploration_strength": 2.0,
        "exploitation_strength": 0.5,
    })
    
    new_params = field.get_field_parameters()
    
    assert new_params["exploration_strength"] == 2.0
    assert new_params["exploitation_strength"] == 0.5
    assert new_params["expansion_strength"] == original_params["expansion_strength"]


def test_state_attractiveness(field):
    """测试状态吸引力计算"""
    state = {
        "recent_prediction_error": 0.8,
        "novelty": 0.9,
        "capability_level": 0.4,
        "recent_success_rate": 0.5,
        "recent_growth_rate": 0.1,
    }
    
    gradient = field.compute_gradient(state)
    attractiveness = field.compute_state_attractiveness(state, gradient)
    
    assert attractiveness > 0


def test_visualize_gradient(field):
    """测试梯度可视化"""
    state = {
        "recent_prediction_error": 0.5,
        "novelty": 0.6,
        "capability_level": 0.5,
        "recent_success_rate": 0.5,
        "recent_growth_rate": 0.1,
    }
    
    gradient = field.compute_gradient(state)
    visualization = field.visualize_gradient(gradient)
    
    assert isinstance(visualization, str)
    assert "探索" in visualization
    assert "利用" in visualization
    assert "扩张" in visualization


def test_compute_trajectory(field):
    """测试轨迹计算"""
    initial_state = {
        "capability_level": 0.5,
        "novelty": 0.8,
        "recent_prediction_error": 0.6,
        "recent_success_rate": 0.5,
        "recent_growth_rate": 0.1,
    }
    
    trajectory = field.compute_trajectory(initial_state, time_steps=5)
    
    assert len(trajectory) == 5
    for state, gradient in trajectory:
        assert "capability_level" in state
        assert isinstance(gradient, MotivationGradient)


def test_zero_total_potential(field):
    """测试零势能情况"""
    # 极端情况：所有势能都为0
    state = {
        "recent_prediction_error": 0.0,
        "novelty": 0.0,
        "capability_level": 0.5,
        "recent_success_rate": 0.0,
        "recent_growth_rate": 0.0,
    }
    
    gradient = field.compute_gradient(state)
    
    # 当只有expansion有值时（因为capability_level=0.5会产生一些expansion势能）
    # 验证归一化是否正确：三个分量之和应该为1
    total = (
        gradient.exploration_component +
        gradient.exploitation_component +
        gradient.expansion_component
    )
    assert abs(total - 1.0) < 0.01
    
    # 验证expansion势能确实存在
    assert gradient.expansion_component > 0


def test_boundary_sensitivity(field):
    """测试边界敏感度"""
    # 在边界附近的状态
    boundary_state = {
        "capability_level": 0.8,  # 接近边界
        "recent_growth_rate": 0.2,
        "recent_prediction_error": 0.3,
        "novelty": 0.5,
        "recent_success_rate": 0.7,
    }
    
    # 远离边界的状态
    far_state = {
        "capability_level": 0.3,  # 远离边界
        "recent_growth_rate": 0.2,
        "recent_prediction_error": 0.3,
        "novelty": 0.5,
        "recent_success_rate": 0.7,
    }
    
    boundary_gradient = field.compute_gradient(boundary_state)
    far_gradient = field.compute_gradient(far_state)
    
    # 边界附近扩张分量应该更高
    assert boundary_gradient.expansion_component > far_gradient.expansion_component
