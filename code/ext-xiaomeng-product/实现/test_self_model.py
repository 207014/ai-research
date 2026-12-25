"""
DN-Growth 通用智能 — SelfModel 测试套件
"""

import pytest
import time
import tempfile
import os
from self_model import (
    SelfModel,
    CapabilityAssessment,
    ExperienceStats,
    GrowthTrajectory,
    KnowledgeMap,
)


def test_self_model_initialization():
    """测试初始化"""
    model = SelfModel(identity="test_agent")
    
    assert model.identity == "test_agent"
    assert len(model.capabilities) == 0
    assert model.experience_stats.total_episodes == 0
    assert model.current_state == "idle"


def test_capability_assessment_update():
    """测试能力评估更新"""
    model = SelfModel()
    
    # 初始能力为 0
    assert model.assess_capability("file_operations") == 0.0
    
    # 一次成功
    model.update_capability("file_operations", success=True)
    level1 = model.assess_capability("file_operations")
    assert level1 > 0.0
    
    # 多次成功后能力提升
    for _ in range(10):
        model.update_capability("file_operations", success=True)
    
    level2 = model.assess_capability("file_operations")
    assert level2 > level1
    assert level2 > 0.8  # 高成功率


def test_capability_decline():
    """测试能力下降"""
    model = SelfModel()
    
    # 先建立高能力
    for _ in range(10):
        model.update_capability("task_x", success=True)
    
    level_high = model.assess_capability("task_x")
    assert level_high > 0.8
    
    # 连续失败
    for _ in range(20):
        model.update_capability("task_x", success=False)
    
    level_low = model.assess_capability("task_x")
    assert level_low < level_high
    assert level_low < 0.3  # 能力下降


def test_experience_stats_update():
    """测试经验统计更新"""
    model = SelfModel()
    
    episode_data = {
        "actions_count": 5,
        "learned": True,
        "goal_achieved": True,
        "was_exploration": True,
    }
    
    model.update_from_episode(episode_data)
    
    assert model.experience_stats.total_episodes == 1
    assert model.experience_stats.total_actions == 5
    assert model.experience_stats.rules_learned == 1
    assert model.experience_stats.goals_achieved == 1
    assert model.experience_stats.exploration_steps == 1


def test_growth_trajectory():
    """测试成长轨迹"""
    trajectory = GrowthTrajectory(max_history=10)
    
    # 添加递增数据点
    for i in range(5):
        trajectory.add_datapoint(
            rules_count=i * 10,
            capability_avg=i * 0.1,
            prediction_accuracy=0.5 + i * 0.05,
            exploration_rate=0.5,
        )
        time.sleep(0.01)  # 确保时间戳不同
    
    # 成长率应该为正
    growth_rate = trajectory.recent_growth_rate(window=5)
    assert growth_rate > 0


def test_stagnation_detection():
    """测试停滞检测"""
    trajectory = GrowthTrajectory()
    
    # 添加无变化数据点
    for _ in range(25):
        trajectory.add_datapoint(
            rules_count=100,
            capability_avg=0.7,
            prediction_accuracy=0.8,
            exploration_rate=0.5,
        )
        time.sleep(0.001)
    
    # 应该检测到停滞
    assert trajectory.stagnation_detected(window=20)


def test_knowledge_map():
    """测试知识地图"""
    km = KnowledgeMap()
    
    # 标记已知领域
    km.mark_known("file_ops", confidence=0.8)
    assert "file_ops" in km.get_known_domains()
    assert km.confidence_in("file_ops") == 0.8
    
    # 标记知识盲区
    km.mark_gap("visual_perception")
    assert "visual_perception" in km.get_knowledge_gaps()
    
    # 已知领域不在盲区
    assert "file_ops" not in km.get_knowledge_gaps()


def test_identify_knowledge_gaps():
    """测试识别知识盲区"""
    model = SelfModel()
    
    # 低能力领域应被识别为盲区（需要多次失败才能低于0.3）
    for _ in range(15):
        model.update_capability("weak_skill", success=False)
    
    gaps = model.identify_knowledge_gaps()
    assert "weak_skill" in gaps


def test_identity_summary():
    """测试自我描述"""
    model = SelfModel(identity="test_bot")
    
    for _ in range(5):
        model.update_capability("coding", success=True)
    
    model.update_from_episode({"learned": True, "goal_achieved": True})
    
    summary = model.get_identity_summary()
    
    assert "test_bot" in summary
    assert "1 episodes" in summary or "1 rules" in summary
    assert "coding" in summary


def test_checkpoint_save_load():
    """测试检查点保存和加载"""
    model1 = SelfModel(identity="persistent_agent")
    
    # 积累一些经验
    for _ in range(10):
        model1.update_capability("skill_a", success=True)
    
    model1.update_from_episode({
        "actions_count": 20,
        "learned": True,
        "goal_achieved": True,
    })
    
    # 保存
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        filepath = f.name
    
    try:
        model1.save_checkpoint(filepath)
        
        # 加载
        model2 = SelfModel.load_checkpoint(filepath)
        
        # 验证恢复
        assert model2.identity == "persistent_agent"
        assert model2.assess_capability("skill_a") == model1.assess_capability("skill_a")
        assert model2.experience_stats.total_episodes == 1
        assert model2.experience_stats.rules_learned == 1
        
    finally:
        os.unlink(filepath)


def test_preference_tracking():
    """测试偏好跟踪"""
    model = SelfModel()
    
    # 初始偏好平衡
    assert model.preferences["exploration"] == 0.5
    assert model.preferences["exploitation"] == 0.5
    
    # 偏好可以被修改（实际中通过经验学习）
    model.preferences["exploration"] = 0.7
    assert model.preferences["exploration"] == 0.7


def test_capability_confidence_increase():
    """测试能力置信度随证据增加"""
    model = SelfModel()
    
    # 第一次尝试：低置信度
    model.update_capability("new_task", success=True)
    cap1 = model.capabilities["new_task"]
    initial_confidence = cap1.confidence
    assert initial_confidence < 0.6
    
    # 多次尝试后：高置信度
    for _ in range(10):
        model.update_capability("new_task", success=True)
    
    cap2 = model.capabilities["new_task"]
    # 置信度应该增加（除非已达到上限0.95）
    assert cap2.confidence >= initial_confidence
    assert cap2.confidence > 0.8
    assert cap2.evidence_count == 11  # 1 + 10


def test_trajectory_max_history():
    """测试轨迹历史上限"""
    trajectory = GrowthTrajectory(max_history=5)
    
    # 添加超过上限的数据点
    for i in range(10):
        trajectory.add_datapoint(
            rules_count=i,
            capability_avg=0.5,
            prediction_accuracy=0.5,
            exploration_rate=0.5,
        )
    
    # 应该只保留最近 5 个
    exported = trajectory.export_trajectory()
    assert len(exported) == 5
    assert exported[0]["rules_count"] == 5  # 最早的是第 6 个（索引5）


def test_multiple_episode_updates():
    """测试多次经历更新"""
    model = SelfModel()
    
    # 第一次经历：探索成功
    model.update_from_episode({
        "actions_count": 3,
        "learned": True,
        "goal_achieved": True,
        "was_exploration": True,
    })
    
    # 第二次经历：利用失败
    model.update_from_episode({
        "actions_count": 2,
        "learned": False,
        "goal_achieved": False,
        "was_exploration": False,
    })
    
    stats = model.experience_stats
    assert stats.total_episodes == 2
    assert stats.total_actions == 5
    assert stats.rules_learned == 1
    assert stats.goals_achieved == 1
    assert stats.goals_failed == 1
    assert stats.exploration_steps == 1
    assert stats.exploitation_steps == 1


def test_knowledge_map_gap_to_known():
    """测试知识盲区转为已知"""
    km = KnowledgeMap()
    
    # 初始是盲区
    km.mark_gap("mystery_domain")
    assert "mystery_domain" in km.get_knowledge_gaps()
    assert "mystery_domain" not in km.get_known_domains()
    
    # 学会后不再是盲区
    km.mark_known("mystery_domain", confidence=0.7)
    assert "mystery_domain" not in km.get_knowledge_gaps()
    assert "mystery_domain" in km.get_known_domains()
