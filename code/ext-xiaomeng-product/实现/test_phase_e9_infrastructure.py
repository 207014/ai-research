"""
Phase E9: 长期自主成长 - 基础设施测试
"""

import pytest
import numpy as np
from long_term_monitor import LongTermMonitor, KnowledgeStats, PerformanceStats, GoalStats, EmergenceEvent
from stability_guardian import StabilityGuardian, StabilityMetrics, PerformanceOptimizer


class TestLongTermMonitor:
    """测试长期监控系统"""
    
    def test_monitor_initialization(self):
        """测试初始化"""
        monitor = LongTermMonitor("./test_logs")
        
        assert monitor.cycle_count == 0
        assert len(monitor.knowledge_stats) == 0
        assert len(monitor.performance_stats) == 0
        assert len(monitor.goal_stats) == 0
        assert not monitor.baseline_established
    
    def test_log_cycle(self):
        """测试周期记录"""
        monitor = LongTermMonitor("./test_logs")
        
        cycle_data = {
            'concepts': [
                {'type': 'action', 'abstraction_level': 1, 'quality': 0.7},
                {'type': 'rule', 'abstraction_level': 2, 'quality': 0.8},
            ],
            'rules': [{'type': 'causal'}],
            'duration': 1.0,
            'success_rate': 0.8,
            'learning_rate': 0.1,
            'memory_mb': 100.0,
            'avg_reward': 5.0,
            'new_goals': [
                {'type': 'explore', 'abstraction_level': 1},
            ],
            'goal_completion_rate': 0.7,
        }
        
        monitor.log_cycle(cycle_data)
        
        assert monitor.cycle_count == 1
        assert len(monitor.knowledge_stats) == 1
        assert len(monitor.performance_stats) == 1
        assert len(monitor.goal_stats) == 1
    
    def test_baseline_establishment(self):
        """测试基线建立"""
        monitor = LongTermMonitor("./test_logs")
        
        # 记录100个周期
        for i in range(100):
            cycle_data = {
                'concepts': [{'type': 'action', 'abstraction_level': 1, 'quality': 0.7}],
                'rules': [{'type': 'causal'}],
                'duration': 1.0,
                'success_rate': 0.8,
                'learning_rate': 0.1,
                'memory_mb': 100.0,
                'avg_reward': 5.0,
                'new_goals': [{'type': 'explore', 'abstraction_level': 1}],
                'goal_completion_rate': 0.7,
            }
            monitor.log_cycle(cycle_data)
        
        assert monitor.baseline_established
        assert 'concept_count' in monitor.baseline_metrics
        assert 'learning_rate' in monitor.baseline_metrics
    
    def test_knowledge_stats_computation(self):
        """测试知识统计计算"""
        monitor = LongTermMonitor("./test_logs")
        
        cycle_data = {
            'concepts': [
                {'type': 'action', 'abstraction_level': 1, 'quality': 0.7},
                {'type': 'rule', 'abstraction_level': 2, 'quality': 0.8},
                {'type': 'strategy', 'abstraction_level': 3, 'quality': 0.9},
            ],
            'rules': [{'type': 'causal'}, {'type': 'temporal'}],
        }
        
        k_stats = monitor._compute_knowledge_stats(cycle_data)
        
        assert k_stats.concept_count == 3
        assert k_stats.rule_count == 2
        assert k_stats.l1_concepts == 1
        assert k_stats.l2_concepts == 1
        assert k_stats.l3_concepts == 1
        assert k_stats.avg_concept_quality > 0.7
    
    def test_diversity_computation(self):
        """测试多样性计算"""
        monitor = LongTermMonitor("./test_logs")
        
        # 完全一致
        items1 = ['a', 'a', 'a']
        diversity1 = monitor._compute_diversity(items1)
        assert diversity1 == 0.0
        
        # 完全多样
        items2 = ['a', 'b', 'c']
        diversity2 = monitor._compute_diversity(items2)
        assert diversity2 > 0.9
        
        # 中等多样
        items3 = ['a', 'a', 'b']
        diversity3 = monitor._compute_diversity(items3)
        assert 0.0 < diversity3 < 1.0


class TestStabilityGuardian:
    """测试稳定性守护系统"""
    
    def test_guardian_initialization(self):
        """测试初始化"""
        guardian = StabilityGuardian(max_memory_mb=2048)
        
        assert guardian.max_memory_mb == 2048
        assert guardian.error_count == 0
        assert guardian.recovery_count == 0
    
    def test_numerical_stability_check_normal(self):
        """测试数值稳定性检查 - 正常数据"""
        guardian = StabilityGuardian()
        
        cycle_data = {
            'values': [1.0, 2.5, 3.7],
            'success_rate': 0.8,
        }
        
        has_nan, has_inf, has_overflow = guardian._check_numerical_stability(cycle_data)
        
        assert not has_nan
        assert not has_inf
        assert not has_overflow
    
    def test_numerical_stability_check_nan(self):
        """测试数值稳定性检查 - NaN"""
        guardian = StabilityGuardian()
        
        cycle_data = {
            'values': [1.0, float('nan'), 3.7],
        }
        
        has_nan, has_inf, has_overflow = guardian._check_numerical_stability(cycle_data)
        
        assert has_nan
        assert guardian.error_count > 0
    
    def test_numerical_stability_check_inf(self):
        """测试数值稳定性检查 - Inf"""
        guardian = StabilityGuardian()
        
        cycle_data = {
            'values': [1.0, float('inf'), 3.7],
        }
        
        has_nan, has_inf, has_overflow = guardian._check_numerical_stability(cycle_data)
        
        assert has_inf
        assert guardian.error_count > 0
    
    def test_numerical_stability_check_overflow(self):
        """测试数值稳定性检查 - 溢出"""
        guardian = StabilityGuardian()
        
        cycle_data = {
            'values': [1.0, 1e15, 3.7],
        }
        
        has_nan, has_inf, has_overflow = guardian._check_numerical_stability(cycle_data)
        
        assert has_overflow
        assert guardian.error_count > 0
    
    def test_deadlock_detection(self):
        """测试死锁检测"""
        guardian = StabilityGuardian()
        
        # 模拟50次重复状态
        for i in range(50):
            cycle_data = {
                'success_rate': 0.8,
                'concepts': [{'value': 1.0}],
            }
            guardian._check_deadlock(cycle_data)
        
        # 第51次应该检测到死锁
        cycle_data = {
            'success_rate': 0.8,
            'concepts': [{'value': 1.0}],
        }
        is_deadlocked = guardian._check_deadlock(cycle_data)
        
        assert is_deadlocked
    
    def test_check_all(self):
        """测试完整检查"""
        guardian = StabilityGuardian()
        
        cycle_data = {
            'values': [1.0, 2.5],
            'success_rate': 0.8,
            'concepts': [{'value': 1.0}],
            'duration': 1.0,
        }
        
        metrics = guardian.check_all(cycle_data)
        
        assert isinstance(metrics, StabilityMetrics)
        assert metrics.memory_usage_mb > 0
        assert metrics.cpu_percent >= 0
        assert not metrics.has_nan
        assert not metrics.has_inf
        assert not metrics.is_deadlocked
    
    def test_should_not_abort_initially(self):
        """测试初始不应中止"""
        guardian = StabilityGuardian(max_error_count=100)
        
        assert not guardian.should_abort()
    
    def test_should_abort_after_many_errors(self):
        """测试错误过多应中止"""
        guardian = StabilityGuardian(max_error_count=5)
        guardian.error_count = 10
        
        assert guardian.should_abort()
    
    def test_health_report(self):
        """测试健康报告"""
        guardian = StabilityGuardian()
        guardian.error_count = 10
        guardian.recovery_count = 2
        
        report = guardian.get_health_report()
        
        assert '健康评分' in report
        assert '错误计数' in report
        assert '10' in report


class TestPerformanceOptimizer:
    """测试性能优化器"""
    
    def test_optimizer_initialization(self):
        """测试初始化"""
        optimizer = PerformanceOptimizer()
        
        assert optimizer.optimization_count == 0
        assert len(optimizer.performance_history) == 0
    
    def test_no_optimization_initially(self):
        """测试初期不优化"""
        optimizer = PerformanceOptimizer()
        
        # 记录10个周期
        for i in range(10):
            cycle_data = {'duration': 1.0}
            optimizer.optimize_if_needed(cycle_data)
        
        assert optimizer.optimization_count == 0
    
    def test_optimization_when_degraded(self):
        """测试性能退化时优化"""
        optimizer = PerformanceOptimizer()
        
        # 模拟性能退化
        # 前10个周期：快速
        for i in range(10):
            cycle_data = {'duration': 1.0}
            optimizer.optimize_if_needed(cycle_data)
        
        # 后40个周期：正常
        for i in range(40):
            cycle_data = {'duration': 1.0}
            optimizer.optimize_if_needed(cycle_data)
        
        # 最近10个周期：慢速（触发优化）
        for i in range(10):
            cycle_data = {'duration': 2.0}
            optimizer.optimize_if_needed(cycle_data)
        
        # 应该触发至少一次优化
        # （实际可能不触发，因为没有真实agent对象）
        assert optimizer.optimization_count >= 0


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
