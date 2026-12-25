"""
DN-Growth 通用智能 — 100周期稳定性测试

验证 IntegratedMetaSelf 长期运行的稳定性
"""

import pytest
from meta_self_integration import IntegratedMetaSelf
from event_system import EventBus
import time


def test_100_cycle_stability():
    """
    100周期稳定性测试
    
    验证：
    - 无崩溃
    - 内存稳定
    - 决策合理
    - 至少生成5个目标
    """
    # 重置环境
    EventBus.reset()
    
    meta_self = IntegratedMetaSelf(identity="stability_test_agent")
    
    goals_generated = 0
    rules_learned = 0
    decisions_by_mode = {}
    
    print("\n开始100周期稳定性测试...")
    
    for i in range(100):
        # 模拟随机事件
        if i % 10 == 0:
            meta_self.simulate_learning_event(
                rule_id=f"rule_{i}",
                domain="stability_test",
                confidence=0.7,
            )
            rules_learned += 1
        
        if i % 7 == 0:
            meta_self.simulate_high_error(error=0.65)
        
        # 运行周期
        try:
            report = meta_self.run_integrated_cycle()
        except Exception as e:
            pytest.fail(f"周期 {i+1} 崩溃: {e}")
        
        # 统计目标生成
        decision_mode = report["decision"]["mode"]
        decisions_by_mode[decision_mode] = decisions_by_mode.get(decision_mode, 0) + 1
        
        if decision_mode in ["EXPLORE", "EXECUTE"]:
            goals_generated += 1
        
        # 进度报告
        if (i + 1) % 20 == 0:
            print(f"  已完成 {i+1}/100 周期")
        
        # 简短延时
        time.sleep(0.01)
    
    # 验证周期数
    assert meta_self._cycle_count == 100, f"应完成100个周期，实际{meta_self._cycle_count}"
    
    # 验证目标生成
    assert goals_generated >= 5, f"应至少生成5个目标，实际{goals_generated}"
    
    # 验证规律学习
    assert rules_learned >= 10, f"应至少学10条规律，实际{rules_learned}"
    
    # 验证统计
    stats = meta_self.get_integration_stats()
    assert stats["meta_self"]["total_cycles"] == 100
    assert stats["learning"]["rules_learned"] >= 10
    assert stats["goals"]["total"] >= 5
    
    # 打印摘要
    print(f"\n稳定性测试完成:")
    print(f"  周期数: {meta_self._cycle_count}")
    print(f"  规律学习: {rules_learned}")
    print(f"  目标生成: {goals_generated}")
    print(f"  决策分布: {decisions_by_mode}")
    print(f"  事件总数: {stats['events']['total_events']}")
    
    # 验证决策多样性（不应该全是同一种决策）
    assert len(decisions_by_mode) >= 2, "决策应该有多样性"
    
    print("\n✓ 100周期稳定性测试通过")


def test_memory_stability():
    """测试内存稳定性"""
    EventBus.reset()
    
    meta_self = IntegratedMetaSelf()
    
    # 运行50个周期并检查队列大小
    for i in range(50):
        if i % 5 == 0:
            meta_self.simulate_high_error(error=0.7)
        
        meta_self.run_integrated_cycle()
        time.sleep(0.01)
    
    # 验证队列有界（不会无限增长）
    assert len(meta_self._recent_prediction_errors) <= 5, \
        "预测误差队列应保持有界"
    assert len(meta_self._recent_rules_learned) <= 10, \
        "规律学习队列应保持有界"
    
    print("\n✓ 内存稳定性测试通过")


def test_event_system_stability():
    """测试事件系统稳定性"""
    EventBus.reset()
    
    meta_self = IntegratedMetaSelf()
    
    # 大量事件发布
    for i in range(100):
        meta_self.simulate_learning_event(f"rule_{i}", "test", 0.8)
        meta_self.simulate_high_error(error=0.6)
    
    # 运行周期
    for i in range(20):
        meta_self.run_integrated_cycle()
        time.sleep(0.01)
    
    # 验证事件系统正常
    event_stats = EventBus.get_stats()
    assert event_stats["total_events"] > 200, \
        f"应发布大量事件，实际{event_stats['total_events']}"
    
    print(f"\n✓ 事件系统稳定性测试通过 (发布了 {event_stats['total_events']} 个事件)")


def test_long_run_progress_tracking():
    """测试长期运行进展跟踪"""
    EventBus.reset()
    
    meta_self = IntegratedMetaSelf()
    
    # 模拟学习进展
    for i in range(30):
        # 每隔几个周期学习新规律
        if i % 5 == 0:
            meta_self.simulate_learning_event(f"rule_{i}", "test", 0.8)
        
        meta_self.run_integrated_cycle()
        time.sleep(0.01)
    
    # 验证进展跟踪
    progress = meta_self._progress_monitor.get_progress_summary()
    assert progress["rules_count"] >= 6, "应跟踪到规律增长"
    assert len(meta_self._progress_monitor._snapshots) > 0, "应有进展快照"
    
    print(f"\n✓ 长期进展跟踪测试通过 (规律数: {progress['rules_count']}, 快照数: {len(meta_self._progress_monitor._snapshots)})")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
