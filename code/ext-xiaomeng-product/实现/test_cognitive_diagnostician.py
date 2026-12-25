"""
DN-Growth 通用智能 — Cognitive Diagnostician Tests

测试认知诊断器的5种瓶颈识别能力
"""

import pytest
import time
from unittest.mock import Mock

from cognitive_diagnostician import (
    CognitiveDiagnostician,
    BottleneckType,
    CognitiveBottleneck,
    DiagnosisResult,
)
from self_model import SelfModel, CapabilityAssessment
from progress_monitor import ProgressMonitor


@pytest.fixture
def mock_self_model():
    """创建mock的self_model"""
    model = Mock(spec=SelfModel)
    model.capabilities = {}
    model.identify_knowledge_gaps = Mock(return_value=[])
    return model


@pytest.fixture
def mock_progress_monitor():
    """创建mock的progress_monitor"""
    monitor = Mock(spec=ProgressMonitor)
    monitor.get_progress_rate = Mock(return_value=0.1)
    return monitor


@pytest.fixture
def diagnostician(mock_self_model, mock_progress_monitor):
    """创建诊断器实例"""
    return CognitiveDiagnostician(mock_self_model, mock_progress_monitor)


# ============================================================================
# 测试1-5: 5种瓶颈类型识别
# ============================================================================

def test_identify_capability_bottleneck(diagnostician, mock_self_model):
    """测试1: 识别能力瓶颈"""
    # 设置能力不足的领域
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math",
            level=0.2,  # 低于阈值0.4
            confidence=0.8,
            evidence_count=10,
            last_updated=time.time(),
            success_rate=0.2,
            recent_trend="declining"
        ),
        "logic": CapabilityAssessment(
            domain="logic",
            level=0.7,
            confidence=0.9,
            evidence_count=20,
            last_updated=time.time(),
            success_rate=0.7,
            recent_trend="stable"
        ),
    }
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    result = diagnostician.diagnose(context)
    
    assert result.primary_bottleneck is not None
    assert result.primary_bottleneck.type == BottleneckType.CAPABILITY
    assert "math" in result.primary_bottleneck.root_cause
    assert result.primary_bottleneck.severity > 0.5


def test_identify_knowledge_bottleneck(diagnostician, mock_self_model):
    """测试2: 识别知识瓶颈"""
    # 设置知识盲区
    mock_self_model.capabilities = {}
    mock_self_model.identify_knowledge_gaps = Mock(
        return_value=["physics", "chemistry", "biology"]
    )
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    result = diagnostician.diagnose(context)
    
    assert result.primary_bottleneck is not None
    assert result.primary_bottleneck.type == BottleneckType.KNOWLEDGE
    assert len(result.primary_bottleneck.affected_domains) > 0
    assert "physics" in result.primary_bottleneck.affected_domains


def test_identify_strategy_bottleneck(diagnostician, mock_self_model, mock_progress_monitor):
    """测试3: 识别策略瓶颈"""
    # 设置策略问题：高探索率但进展停滞
    mock_self_model.capabilities = {}
    mock_self_model.identify_knowledge_gaps = Mock(return_value=[])
    mock_progress_monitor.get_progress_rate = Mock(return_value=0.0001)  # 停滞
    
    context = {
        "exploration_rate": 0.8,  # 高探索率
        "goals_generated_recent": 5,
        "environments_explored": 3
    }
    result = diagnostician.diagnose(context)
    
    assert result.primary_bottleneck is not None
    assert result.primary_bottleneck.type == BottleneckType.STRATEGY
    assert "探索" in result.primary_bottleneck.root_cause


def test_identify_motivation_bottleneck(diagnostician, mock_self_model):
    """测试4: 识别动机瓶颈"""
    # 设置动机问题：目标生成率低
    mock_self_model.capabilities = {}
    mock_self_model.identify_knowledge_gaps = Mock(return_value=[])
    
    context = {
        "exploration_rate": 0.5,
        "goals_generated_recent": 1,  # 很少生成目标
        "environments_explored": 3
    }
    result = diagnostician.diagnose(context)
    
    assert result.primary_bottleneck is not None
    assert result.primary_bottleneck.type == BottleneckType.MOTIVATION
    assert "目标生成率" in result.primary_bottleneck.root_cause or "动机" in result.primary_bottleneck.root_cause


def test_identify_environment_bottleneck(diagnostician, mock_self_model):
    """测试5: 识别环境瓶颈"""
    # 设置环境问题：环境单一
    mock_self_model.capabilities = {}
    mock_self_model.identify_knowledge_gaps = Mock(return_value=[])
    
    context = {
        "exploration_rate": 0.5,
        "goals_generated_recent": 5,
        "environments_explored": 1  # 只探索了1个环境
    }
    result = diagnostician.diagnose(context)
    
    assert result.primary_bottleneck is not None
    assert result.primary_bottleneck.type == BottleneckType.ENVIRONMENT
    assert "环境" in result.primary_bottleneck.root_cause


# ============================================================================
# 测试6-10: 诊断结果结构
# ============================================================================

def test_diagnosis_returns_complete_result(diagnostician, mock_self_model):
    """测试6: 诊断返回完整结果"""
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.2, confidence=0.8, evidence_count=10,
            last_updated=time.time(), success_rate=0.2, recent_trend="declining"
        ),
    }
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    result = diagnostician.diagnose(context)
    
    assert isinstance(result, DiagnosisResult)
    assert result.primary_bottleneck is not None
    assert isinstance(result.secondary_bottlenecks, list)
    assert 0.0 <= result.overall_health <= 1.0
    assert isinstance(result.diagnosis_summary, str)


def test_healthy_system_diagnosis(diagnostician, mock_self_model):
    """测试7: 健康系统的诊断"""
    # 设置健康状态：所有能力正常
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.8, confidence=0.9, evidence_count=20,
            last_updated=time.time(), success_rate=0.8, recent_trend="improving"
        ),
    }
    mock_self_model.identify_knowledge_gaps = Mock(return_value=[])
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    result = diagnostician.diagnose(context)
    
    assert result.primary_bottleneck is None
    assert len(result.secondary_bottlenecks) == 0
    assert result.overall_health > 0.8


def test_multiple_bottlenecks_prioritization(diagnostician, mock_self_model):
    """测试8: 多个瓶颈的优先级排序"""
    # 设置多个瓶颈
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.15, confidence=0.8, evidence_count=10,
            last_updated=time.time(), success_rate=0.15, recent_trend="declining"
        ),
    }
    mock_self_model.identify_knowledge_gaps = Mock(return_value=["physics"])
    
    context = {
        "exploration_rate": 0.5,
        "goals_generated_recent": 1,  # 动机问题
        "environments_explored": 1  # 环境问题
    }
    result = diagnostician.diagnose(context)
    
    # 主要瓶颈应该是最严重的
    assert result.primary_bottleneck is not None
    assert len(result.secondary_bottlenecks) > 0
    # 主要瓶颈严重程度应该最高
    for secondary in result.secondary_bottlenecks:
        assert result.primary_bottleneck.severity >= secondary.severity


def test_bottleneck_has_evidence(diagnostician, mock_self_model):
    """测试9: 瓶颈包含证据"""
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.2, confidence=0.8, evidence_count=10,
            last_updated=time.time(), success_rate=0.2, recent_trend="declining"
        ),
    }
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    result = diagnostician.diagnose(context)
    
    assert result.primary_bottleneck is not None
    assert isinstance(result.primary_bottleneck.evidence, list)
    assert len(result.primary_bottleneck.evidence) > 0


def test_bottleneck_has_suggested_actions(diagnostician, mock_self_model):
    """测试10: 瓶颈包含建议行动"""
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.2, confidence=0.8, evidence_count=10,
            last_updated=time.time(), success_rate=0.2, recent_trend="declining"
        ),
    }
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    result = diagnostician.diagnose(context)
    
    assert result.primary_bottleneck is not None
    assert isinstance(result.primary_bottleneck.suggested_actions, list)
    assert len(result.primary_bottleneck.suggested_actions) > 0


# ============================================================================
# 测试11-15: 历史追踪和分析
# ============================================================================

def test_diagnosis_history_tracking(diagnostician, mock_self_model):
    """测试11: 诊断历史追踪"""
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.2, confidence=0.8, evidence_count=10,
            last_updated=time.time(), success_rate=0.2, recent_trend="declining"
        ),
    }
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    
    # 执行多次诊断
    for _ in range(5):
        diagnostician.diagnose(context)
    
    history = diagnostician.get_diagnosis_history(limit=10)
    assert len(history) == 5


def test_bottleneck_type_distribution(diagnostician, mock_self_model):
    """测试12: 瓶颈类型分布统计"""
    # 诊断能力瓶颈3次
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.2, confidence=0.8, evidence_count=10,
            last_updated=time.time(), success_rate=0.2, recent_trend="declining"
        ),
    }
    mock_self_model.identify_knowledge_gaps = Mock(return_value=[])
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    
    for _ in range(3):
        diagnostician.diagnose(context)
    
    distribution = diagnostician.get_bottleneck_type_distribution()
    assert distribution[BottleneckType.CAPABILITY.value] == 3


def test_recurring_bottleneck_detection(diagnostician, mock_self_model):
    """测试13: 检测反复出现的瓶颈"""
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.2, confidence=0.8, evidence_count=10,
            last_updated=time.time(), success_rate=0.2, recent_trend="declining"
        ),
    }
    mock_self_model.identify_knowledge_gaps = Mock(return_value=[])
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    
    # 诊断5次
    for _ in range(5):
        diagnostician.diagnose(context)
    
    # 应该检测到能力瓶颈反复出现
    is_recurring = diagnostician.is_bottleneck_recurring(BottleneckType.CAPABILITY, window=5)
    assert is_recurring is True


def test_confidence_levels(diagnostician, mock_self_model):
    """测试14: 诊断置信度"""
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.2, confidence=0.8, evidence_count=10,
            last_updated=time.time(), success_rate=0.2, recent_trend="declining"
        ),
    }
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    result = diagnostician.diagnose(context)
    
    assert result.primary_bottleneck is not None
    assert 0.0 <= result.primary_bottleneck.confidence <= 1.0


def test_severity_calculation(diagnostician, mock_self_model):
    """测试15: 严重程度计算"""
    # 非常低的能力水平
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.1, confidence=0.8, evidence_count=10,
            last_updated=time.time(), success_rate=0.1, recent_trend="declining"
        ),
    }
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    result = diagnostician.diagnose(context)
    
    assert result.primary_bottleneck is not None
    # 能力越低，严重程度应该越高
    assert result.primary_bottleneck.severity > 0.8
    assert 0.0 <= result.primary_bottleneck.severity <= 1.0


# ============================================================================
# 额外测试
# ============================================================================

def test_diagnosis_summary_generation(diagnostician, mock_self_model):
    """测试16: 诊断摘要生成"""
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.2, confidence=0.8, evidence_count=10,
            last_updated=time.time(), success_rate=0.2, recent_trend="declining"
        ),
    }
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    result = diagnostician.diagnose(context)
    
    assert result.diagnosis_summary
    assert len(result.diagnosis_summary) > 0
    # 摘要应该包含瓶颈类型
    assert result.primary_bottleneck.type.value in result.diagnosis_summary


def test_overall_health_score(diagnostician, mock_self_model):
    """测试17: 整体健康评分"""
    # 严重的能力瓶颈
    mock_self_model.capabilities = {
        "math": CapabilityAssessment(
            domain="math", level=0.1, confidence=0.8, evidence_count=10,
            last_updated=time.time(), success_rate=0.1, recent_trend="declining"
        ),
    }
    
    context = {"exploration_rate": 0.5, "goals_generated_recent": 5, "environments_explored": 3}
    result = diagnostician.diagnose(context)
    
    # 有严重瓶颈时，健康度应该较低
    assert result.overall_health < 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
