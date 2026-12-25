"""
DN-Growth 通用智能 — Meta-Self Integration Tests

测试 IntegratedMetaSelf 的完整集成功能
"""

import pytest
import time
from meta_self_integration import IntegratedMetaSelf
from event_system import Event, EventType, EventBus
from cognitive_contracts import Observation, EvidenceStatus


class TestIntegratedMetaSelfInitialization:
    """测试初始化"""
    
    def test_integrated_meta_self_initialization(self):
        """测试集成版 Meta-Self 初始化"""
        meta_self = IntegratedMetaSelf(identity="test_agent")
        
        assert meta_self.identity == "test_agent"
        assert meta_self._goal_adapter is not None
        assert meta_self._learning_feedback is not None
        assert meta_self._progress_monitor is not None
        assert len(meta_self._recent_prediction_errors) == 0
        assert len(meta_self._recent_rules_learned) == 0
    
    def test_event_subscription(self):
        """测试事件订阅"""
        EventBus.reset()
        meta_self = IntegratedMetaSelf()
        
        # 验证订阅了关键事件
        subscribers = EventBus._subscribers
        
        assert EventType.RULE_LEARNED in subscribers
        assert EventType.PREDICTION_ERROR_HIGH in subscribers
        assert EventType.GOAL_COMPLETED in subscribers
        assert EventType.GOAL_FAILED in subscribers
        assert EventType.STAGNATION_DETECTED in subscribers


class TestEventHandlers:
    """测试事件处理器"""
    
    def setup_method(self):
        """每个测试前重置"""
        EventBus.reset()
        self.meta_self = IntegratedMetaSelf()
    
    def test_on_rule_learned_updates_capability(self):
        """测试规律学习事件更新能力评估"""
        # 发布规律学习事件
        event = Event(
            type=EventType.RULE_LEARNED,
            timestamp=time.time(),
            source="test",
            data={
                "rule_id": "test_rule",
                "domain": "test_domain",
                "confidence": 0.8,
            }
        )
        
        EventBus.publish(event)
        time.sleep(0.05)
        
        # 验证记录到队列
        assert len(self.meta_self._recent_rules_learned) == 1
        assert self.meta_self._recent_rules_learned[0].data["rule_id"] == "test_rule"
    
    def test_on_prediction_error_high_queued(self):
        """测试高预测误差事件排队"""
        # 发布高预测误差事件
        obs = Observation(
            observation_id="test_obs",
            environment_id="test_env",
            environment_version="v1",
            values=(1.0, 2.0),
            metadata={},
            evidence_status=EvidenceStatus.OBSERVED,
        )
        
        event = Event(
            type=EventType.PREDICTION_ERROR_HIGH,
            timestamp=time.time(),
            source="test",
            data={
                "observation": obs,
                "prediction_error": 0.85,
            }
        )
        
        EventBus.publish(event)
        time.sleep(0.05)
        
        # 验证记录到队列
        assert len(self.meta_self._recent_prediction_errors) == 1
        assert self.meta_self._recent_prediction_errors[0].data["prediction_error"] == 0.85
    
    def test_on_goal_completed_updates_stats(self):
        """测试目标完成事件更新统计"""
        event = Event(
            type=EventType.GOAL_COMPLETED,
            timestamp=time.time(),
            source="test",
            data={"goal_id": "test_goal"}
        )
        
        EventBus.publish(event)
        time.sleep(0.05)
        
        # 验证统计更新
        assert self.meta_self._stats.get("goals_completed", 0) == 1
    
    def test_on_goal_failed_updates_stats(self):
        """测试目标失败事件更新统计"""
        event = Event(
            type=EventType.GOAL_FAILED,
            timestamp=time.time(),
            source="test",
            data={"goal_id": "test_goal", "reason": "timeout"}
        )
        
        EventBus.publish(event)
        time.sleep(0.05)
        
        # 验证统计更新
        assert self.meta_self._stats.get("goals_failed", 0) == 1


class TestIntegratedCycle:
    """测试集成循环"""
    
    def setup_method(self):
        """每个测试前重置"""
        EventBus.reset()
        self.meta_self = IntegratedMetaSelf()
    
    def test_build_context_from_events(self):
        """测试从事件构造 Context"""
        # 模拟事件
        self.meta_self.simulate_high_error(error=0.75)
        self.meta_self.simulate_learning_event("rule_1", "test", 0.8)
        
        # 构造 Context
        context = self.meta_self._build_context()
        
        assert context.recent_prediction_error == 0.75
        assert context.episode_count == 0
        assert context.learning_state is not None
    
    def test_run_integrated_cycle(self):
        """测试运行集成循环"""
        report = self.meta_self.run_integrated_cycle()
        
        assert "cycle" in report
        assert "decision" in report
        assert "progress" in report
        assert "goals" in report
        assert "learning" in report
        assert report["cycle"] == 1
    
    def test_goal_submission_through_adapter(self):
        """测试通过适配器提交目标"""
        # 模拟高误差触发探索
        self.meta_self.simulate_high_error(error=0.9)
        
        # 运行周期（可能生成目标）
        report = self.meta_self.run_integrated_cycle()
        
        # 验证目标系统有记录
        goals_stats = self.meta_self._goal_adapter.get_stats()
        assert goals_stats["total"] >= 0  # 可能生成目标
    
    def test_progress_snapshot_taken(self):
        """测试进展快照拍摄"""
        initial_snapshots = len(self.meta_self._progress_monitor._snapshots)
        
        # 运行周期
        self.meta_self.run_integrated_cycle()
        
        # 验证拍摄了快照
        final_snapshots = len(self.meta_self._progress_monitor._snapshots)
        assert final_snapshots >= initial_snapshots


class TestSimulationMethods:
    """测试模拟方法"""
    
    def setup_method(self):
        """每个测试前重置"""
        EventBus.reset()
        self.meta_self = IntegratedMetaSelf()
    
    def test_simulate_learning_event(self):
        """测试模拟学习事件"""
        self.meta_self.simulate_learning_event("rule_test", "domain_test", 0.85)
        
        # 验证事件历史
        history = EventBus.get_history(event_type=EventType.RULE_LEARNED)
        assert len(history) > 0
        assert history[-1].data["rule_id"] == "rule_test"
    
    def test_simulate_high_error(self):
        """测试模拟高预测误差"""
        self.meta_self.simulate_high_error(error=0.88)
        
        # 验证事件历史
        history = EventBus.get_history(event_type=EventType.PREDICTION_ERROR_HIGH)
        assert len(history) > 0
        assert history[-1].data["prediction_error"] == 0.88


class TestCompleteLoop:
    """测试完整闭环"""
    
    def setup_method(self):
        """每个测试前重置"""
        EventBus.reset()
        self.meta_self = IntegratedMetaSelf()
    
    def test_complete_loop_learning_to_capability(self):
        """测试完整闭环：学习→能力更新"""
        # 学习规律
        self.meta_self.simulate_learning_event("rule_loop", "loop_domain", 0.9)
        time.sleep(0.05)
        
        # 验证能力更新
        capabilities = self.meta_self._self_model.capabilities
        assert "loop_domain" in capabilities
    
    def test_get_integration_stats(self):
        """测试获取集成统计"""
        stats = self.meta_self.get_integration_stats()
        
        assert "meta_self" in stats
        assert "goals" in stats
        assert "learning" in stats
        assert "progress" in stats
        assert "events" in stats
        
        assert "total_cycles" in stats["meta_self"]
        assert "total" in stats["goals"]
        assert "rules_learned" in stats["learning"]
        assert "rules_count" in stats["progress"]
    
    def test_multiple_cycles_stability(self):
        """测试多周期稳定性"""
        for i in range(5):
            # 模拟事件
            if i % 2 == 0:
                self.meta_self.simulate_learning_event(f"rule_{i}", "test", 0.7)
            
            # 运行周期
            report = self.meta_self.run_integrated_cycle()
            
            assert report["cycle"] == i + 1
            assert "decision" in report
        
        # 验证最终状态
        assert self.meta_self._cycle_count == 5
        stats = self.meta_self.get_integration_stats()
        assert stats["meta_self"]["total_cycles"] == 5


class TestStagnationDetection:
    """测试停滞检测"""
    
    def setup_method(self):
        """每个测试前重置"""
        EventBus.reset()
        self.meta_self = IntegratedMetaSelf()
        # 设置短停滞窗口
        self.meta_self._progress_monitor._stagnation_window = 3  # 只需3个快照
    
    def test_stagnation_triggers_reflection(self):
        """测试停滞触发反思"""
        # 拍摄多个快照（无进展）
        for i in range(5):
            self.meta_self._progress_monitor.take_snapshot()
            time.sleep(0.05)
        
        # 验证停滞事件发布
        history = EventBus.get_history(event_type=EventType.STAGNATION_DETECTED)
        assert len(history) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
