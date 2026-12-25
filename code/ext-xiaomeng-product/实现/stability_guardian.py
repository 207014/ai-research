"""
Phase E9: 长期自主成长 - 稳定性守护系统

10,000周期运行稳定性保障，检测并自动恢复各种异常情况
"""

import psutil
import numpy as np
import warnings
from typing import Dict, Any, List, Optional
from collections import deque
from dataclasses import dataclass
import traceback
import time


@dataclass
class StabilityMetrics:
    """稳定性指标"""
    memory_usage_mb: float
    cpu_percent: float
    has_nan: bool
    has_inf: bool
    has_overflow: bool
    is_deadlocked: bool
    error_count: int


class StabilityGuardian:
    """
    长期运行稳定性守护系统
    
    功能：
    1. 数值稳定性检查（NaN/Inf/溢出）
    2. 内存泄漏检测和清理
    3. 死锁检测和恢复
    4. 异常自动恢复
    5. 性能监控和优化
    """
    
    def __init__(self, max_memory_mb: float = 4096, max_error_count: int = 100):
        """
        初始化稳定性守护
        
        参数：
        - max_memory_mb: 最大内存使用（MB）
        - max_error_count: 最大错误计数
        """
        self.max_memory_mb = max_memory_mb
        self.max_error_count = max_error_count
        
        # 监控数据
        self.error_count = 0
        self.recovery_count = 0
        self.cleanup_count = 0
        
        # 状态历史（用于死锁检测）
        self.state_history = deque(maxlen=100)
        
        # 性能基线
        self.baseline_memory = None
        self.baseline_cpu = None
        
        # 恢复策略计数
        self.recovery_strategies_used = {
            'numerical_reset': 0,
            'memory_cleanup': 0,
            'perturbation': 0,
            'state_rollback': 0,
        }
    
    def check_all(self, cycle_data: Dict[str, Any]) -> StabilityMetrics:
        """
        执行所有稳定性检查
        
        返回：稳定性指标
        """
        # 1. 数值稳定性
        has_nan, has_inf, has_overflow = self._check_numerical_stability(cycle_data)
        
        # 2. 内存检查
        memory_mb = self._check_memory()
        
        # 3. CPU使用
        cpu_percent = psutil.cpu_percent(interval=0.1)
        
        # 4. 死锁检测
        is_deadlocked = self._check_deadlock(cycle_data)
        
        # 5. 建立基线（首次）
        if self.baseline_memory is None:
            self.baseline_memory = memory_mb
            self.baseline_cpu = cpu_percent
        
        return StabilityMetrics(
            memory_usage_mb=memory_mb,
            cpu_percent=cpu_percent,
            has_nan=has_nan,
            has_inf=has_inf,
            has_overflow=has_overflow,
            is_deadlocked=is_deadlocked,
            error_count=self.error_count
        )
    
    def _check_numerical_stability(self, cycle_data: Dict) -> tuple:
        """
        检查数值稳定性
        
        返回：(has_nan, has_inf, has_overflow)
        """
        has_nan = False
        has_inf = False
        has_overflow = False
        
        # 收集所有数值
        values = self._collect_all_values(cycle_data)
        
        for v in values:
            if isinstance(v, (int, float)):
                # NaN检查
                if np.isnan(v):
                    has_nan = True
                    self.error_count += 1
                    warnings.warn(f"检测到NaN值: {v}")
                
                # Inf检查
                if np.isinf(v):
                    has_inf = True
                    self.error_count += 1
                    warnings.warn(f"检测到Inf值: {v}")
                
                # 溢出检查（非常大的值）
                if abs(v) > 1e10:
                    has_overflow = True
                    self.error_count += 1
                    warnings.warn(f"检测到潜在溢出: {v}")
        
        return has_nan, has_inf, has_overflow
    
    def _collect_all_values(self, data: Any) -> List[float]:
        """递归收集所有数值"""
        values = []
        
        if isinstance(data, dict):
            for v in data.values():
                values.extend(self._collect_all_values(v))
        elif isinstance(data, (list, tuple)):
            for item in data:
                values.extend(self._collect_all_values(item))
        elif isinstance(data, (int, float)):
            values.append(float(data))
        elif isinstance(data, np.ndarray):
            values.extend(data.flatten().tolist())
        
        return values
    
    def _check_memory(self) -> float:
        """
        检查内存使用
        
        返回：当前内存使用（MB）
        """
        process = psutil.Process()
        memory_info = process.memory_info()
        memory_mb = memory_info.rss / 1024 / 1024  # 转换为MB
        
        # 内存泄漏检测
        if self.baseline_memory is not None:
            growth_factor = memory_mb / self.baseline_memory
            
            if growth_factor > 3.0:  # 增长3倍以上
                warnings.warn(f"内存使用异常增长: {self.baseline_memory:.1f}MB → {memory_mb:.1f}MB")
                self.error_count += 1
            
            if memory_mb > self.max_memory_mb:
                warnings.warn(f"内存使用超过限制: {memory_mb:.1f}MB > {self.max_memory_mb}MB")
                self.trigger_cleanup()
        
        return memory_mb
    
    def _check_deadlock(self, cycle_data: Dict) -> bool:
        """
        检测死锁（系统进入重复状态）
        
        返回：是否死锁
        """
        # 提取状态指纹（简化表示）
        state_fingerprint = self._get_state_fingerprint(cycle_data)
        
        # 添加到历史
        self.state_history.append(state_fingerprint)
        
        # 检查是否重复
        if len(self.state_history) >= 50:
            # 检查最近50个状态
            recent = list(self.state_history)[-50:]
            
            # 计算唯一状态数
            unique_states = len(set(recent))
            
            # 如果唯一状态数太少，可能是死锁
            if unique_states < 5:
                warnings.warn(f"检测到潜在死锁: 最近50个周期只有{unique_states}个唯一状态")
                self.error_count += 1
                return True
        
        return False
    
    def _get_state_fingerprint(self, cycle_data: Dict) -> str:
        """生成状态指纹"""
        # 简化表示：只取关键指标
        fingerprint = f"{cycle_data.get('success_rate', 0):.2f}_{len(cycle_data.get('concepts', []))}"
        return fingerprint
    
    def trigger_cleanup(self):
        """触发内存清理"""
        print("🧹 执行内存清理...")
        
        import gc
        gc.collect()
        
        self.cleanup_count += 1
        self.recovery_strategies_used['memory_cleanup'] += 1
        
        print(f"✅ 内存清理完成（第{self.cleanup_count}次）")
    
    def auto_recovery(self, error_type: str, agent: Any = None):
        """
        自动恢复机制
        
        参数：
        - error_type: 错误类型 ('numerical', 'memory', 'deadlock', 'general')
        - agent: 智能体对象（可选）
        """
        self.recovery_count += 1
        
        print(f"🔧 触发自动恢复（类型: {error_type}，第{self.recovery_count}次）")
        
        if error_type == 'numerical':
            # 数值稳定性恢复
            self._recover_numerical(agent)
        
        elif error_type == 'memory':
            # 内存泄漏恢复
            self.trigger_cleanup()
        
        elif error_type == 'deadlock':
            # 死锁恢复
            self._recover_deadlock(agent)
        
        elif error_type == 'general':
            # 通用恢复策略
            self._recover_general(agent)
        
        print(f"✅ 自动恢复完成")
    
    def _recover_numerical(self, agent: Any):
        """数值稳定性恢复"""
        if agent is None:
            return
        
        print("  → 重置数值状态...")
        
        # 策略1：重置NaN/Inf值为合理默认值
        # （假设agent有reset_numerical_state方法）
        if hasattr(agent, 'reset_numerical_state'):
            agent.reset_numerical_state()
        
        self.recovery_strategies_used['numerical_reset'] += 1
    
    def _recover_deadlock(self, agent: Any):
        """死锁恢复"""
        if agent is None:
            return
        
        print("  → 注入扰动打破死锁...")
        
        # 策略：注入随机扰动
        if hasattr(agent, 'inject_perturbation'):
            agent.inject_perturbation(strength=0.1)
        
        self.recovery_strategies_used['perturbation'] += 1
    
    def _recover_general(self, agent: Any):
        """通用恢复策略"""
        if agent is None:
            return
        
        print("  → 执行通用恢复策略...")
        
        # 策略1：清理内存
        self.trigger_cleanup()
        
        # 策略2：状态回滚（如果支持）
        if hasattr(agent, 'rollback_to_checkpoint'):
            agent.rollback_to_checkpoint()
            self.recovery_strategies_used['state_rollback'] += 1
    
    def should_abort(self) -> bool:
        """
        判断是否应该中止运行
        
        返回：是否应该中止
        """
        # 错误计数过多
        if self.error_count > self.max_error_count:
            print(f"❌ 错误计数超过限制: {self.error_count} > {self.max_error_count}")
            return True
        
        # 恢复次数过多
        if self.recovery_count > 50:
            print(f"❌ 恢复次数过多: {self.recovery_count}")
            return True
        
        return False
    
    def get_health_report(self) -> str:
        """生成健康报告"""
        health_score = 100 - min(self.error_count, 100)
        
        report = f"""
### 🏥 系统健康报告

**健康评分**：{health_score}/100

**统计数据**：
- 错误计数：{self.error_count}
- 恢复次数：{self.recovery_count}
- 清理次数：{self.cleanup_count}

**恢复策略使用**：
- 数值重置：{self.recovery_strategies_used['numerical_reset']}次
- 内存清理：{self.recovery_strategies_used['memory_cleanup']}次
- 扰动注入：{self.recovery_strategies_used['perturbation']}次
- 状态回滚：{self.recovery_strategies_used['state_rollback']}次

**系统状态**：{'✅ 健康' if health_score >= 90 else '⚠️ 需关注' if health_score >= 70 else '❌ 异常'}
"""
        
        return report
    
    def safe_execute(self, func, *args, **kwargs):
        """
        安全执行函数（带异常捕获和恢复）
        
        参数：
        - func: 要执行的函数
        - *args, **kwargs: 函数参数
        
        返回：(成功, 结果)
        """
        try:
            result = func(*args, **kwargs)
            return True, result
        
        except ValueError as e:
            # 数值错误
            print(f"⚠️ 数值错误: {e}")
            self.auto_recovery('numerical')
            return False, None
        
        except MemoryError as e:
            # 内存错误
            print(f"⚠️ 内存错误: {e}")
            self.auto_recovery('memory')
            return False, None
        
        except Exception as e:
            # 通用错误
            print(f"⚠️ 未知错误: {e}")
            traceback.print_exc()
            self.auto_recovery('general')
            return False, None


class PerformanceOptimizer:
    """
    性能优化器
    
    在长期运行中优化性能，防止性能退化
    """
    
    def __init__(self):
        self.optimization_count = 0
        self.performance_history = deque(maxlen=100)
    
    def optimize_if_needed(self, cycle_data: Dict, agent: Any = None):
        """
        根据需要执行优化
        
        参数：
        - cycle_data: 当前周期数据
        - agent: 智能体对象
        """
        cycle_time = cycle_data.get('duration', 0.0)
        self.performance_history.append(cycle_time)
        
        if len(self.performance_history) < 50:
            return
        
        # 计算性能趋势
        recent_avg = np.mean(list(self.performance_history)[-10:])
        baseline_avg = np.mean(list(self.performance_history)[:10])
        
        # 性能退化检测
        if recent_avg > baseline_avg * 1.5:
            print(f"🔧 检测到性能退化: {baseline_avg:.2f}s → {recent_avg:.2f}s")
            self._optimize_performance(agent)
    
    def _optimize_performance(self, agent: Any):
        """执行性能优化"""
        if agent is None:
            return
        
        print("  → 执行性能优化...")
        
        # 优化策略1：压缩旧记忆
        if hasattr(agent, 'compress_old_memories'):
            agent.compress_old_memories()
        
        # 优化策略2：重建索引
        if hasattr(agent, 'rebuild_indices'):
            agent.rebuild_indices()
        
        self.optimization_count += 1
        print(f"✅ 性能优化完成（第{self.optimization_count}次）")


if __name__ == "__main__":
    # 测试
    print("=== 测试稳定性守护系统 ===\n")
    
    guardian = StabilityGuardian(max_memory_mb=2048)
    
    # 测试1：正常数据
    print("测试1：正常数据")
    cycle_data = {
        'success_rate': 0.8,
        'concepts': [{'value': 1.5}, {'value': 2.3}],
        'duration': 1.0,
    }
    metrics = guardian.check_all(cycle_data)
    print(f"  结果: {metrics}\n")
    
    # 测试2：NaN值
    print("测试2：NaN值")
    cycle_data_nan = {
        'success_rate': float('nan'),
        'concepts': [{'value': 1.5}],
        'duration': 1.0,
    }
    metrics = guardian.check_all(cycle_data_nan)
    print(f"  结果: {metrics}\n")
    
    # 测试3：Inf值
    print("测试3：Inf值")
    cycle_data_inf = {
        'success_rate': 0.8,
        'concepts': [{'value': float('inf')}],
        'duration': 1.0,
    }
    metrics = guardian.check_all(cycle_data_inf)
    print(f"  结果: {metrics}\n")
    
    # 测试4：溢出值
    print("测试4：溢出值")
    cycle_data_overflow = {
        'success_rate': 0.8,
        'concepts': [{'value': 1e15}],
        'duration': 1.0,
    }
    metrics = guardian.check_all(cycle_data_overflow)
    print(f"  结果: {metrics}\n")
    
    # 测试5：死锁检测
    print("测试5：死锁检测（模拟50次重复状态）")
    for i in range(50):
        cycle_data_repeat = {
            'success_rate': 0.8,  # 相同状态
            'concepts': [{'value': 1.0}],
            'duration': 1.0,
        }
        metrics = guardian.check_all(cycle_data_repeat)
    print(f"  最终结果: {metrics}\n")
    
    # 健康报告
    print(guardian.get_health_report())
    
    print("\n✅ 测试完成！")
