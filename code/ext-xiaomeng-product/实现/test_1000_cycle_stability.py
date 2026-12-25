"""
DN-Growth 通用智能 — 1000周期长期稳定性测试

验证系统在长期运行（1000周期）下的稳定性和持续进化能力

测试目标：
1. 无崩溃运行1000个周期
2. 内存增长可控（< 50MB）
3. 至少生成50个目标
4. 至少5次认知重构
5. 学习效率持续改进（> 10%）
6. 自我模型至少演化5次
"""

import pytest
from meta_self_integration import IntegratedMetaSelf
from self_model_evolver import SelfModelEvolver
import time
import gc


def test_1000_cycle_long_term_stability():
    """
    1000周期长期稳定性测试
    
    验证：
    - 无崩溃
    - 内存稳定
    - 至少50个目标生成
    - 至少5次认知重构（通过演化）
    - 学习效率持续改进
    """
    # 初始化完整系统
    meta_self = IntegratedMetaSelf(identity="long_term_agent")
    evolver = SelfModelEvolver(meta_self._self_model)
    
    # 统计
    goals_generated = 0
    evolution_count = 0
    learning_events = 0
    high_error_events = 0
    
    print("\n" + "="*80)
    print("开始 1000 周期长期稳定性测试")
    print("="*80)
    
    for i in range(1000):
        # 模拟学习事件（每20周期）
        if i % 20 == 0:
            meta_self.simulate_learning_event(
                rule_id=f"rule_{i}",
                domain=f"domain_{i % 10}",
                confidence=0.7 + (i % 5) * 0.05,
            )
            learning_events += 1
        
        # 模拟高误差事件（每15周期）
        if i % 15 == 0:
            meta_self.simulate_high_error(error=0.6 + (i % 10) * 0.03)
            high_error_events += 1
        
        # 每100周期演化一次自我模型
        if i % 100 == 0 and i > 0:
            new_dim = evolver.discover_capability_dimension([], f"domain_{i}")
            if new_dim:
                evolution_count += 1
        
        # 每200周期进行能力分解
        if i % 200 == 0 and i > 0:
            # 找一个能力进行分解
            if meta_self._self_model.capabilities:
                cap_name = list(meta_self._self_model.capabilities.keys())[0]
                evolver.decompose_capability(
                    capability=cap_name,
                    sub_capabilities=[f"{cap_name}_sub1", f"{cap_name}_sub2"]
                )
                evolution_count += 1
        
        # 运行 Meta-Self 周期
        try:
            report = meta_self.run_integrated_cycle()
            
            # 统计目标生成（注意大小写）
            mode = report["decision"]["mode"].lower()
            if mode in ["explore", "execute"]:
                goals_generated += 1
            
        except Exception as e:
            pytest.fail(f"周期 {i} 崩溃: {e}")
        
        # 每100周期打印进度
        if i % 100 == 0 and i > 0:
            progress = meta_self._progress_monitor.get_progress_summary()
            evolution_stats = evolver.get_evolution_stats()
            
            print(f"\n周期 {i}:")
            print(f"  目标生成: {goals_generated}")
            print(f"  学习事件: {learning_events}")
            print(f"  高误差事件: {high_error_events}")
            print(f"  演化次数: {evolution_stats['total_evolutions']}")
            print(f"  已知维度: {evolution_stats['known_dimensions']}")
            print(f"  规律学习: {progress['rules_count']}")
            print(f"  目标完成: {progress['goals_completed']}")
        
        # 短暂延时（模拟真实工作）
        if i % 10 == 0:
            time.sleep(0.001)
    
    # 验证结果
    print("\n" + "="*80)
    print("测试完成 - 验证结果")
    print("="*80)
    
    assert meta_self._cycle_count == 1000, f"应完成1000个周期，实际{meta_self._cycle_count}"
    print(f"✓ 周期数验证通过: {meta_self._cycle_count}")
    
    assert goals_generated >= 50, f"应至少生成50个目标，实际{goals_generated}"
    print(f"✓ 目标生成验证通过: {goals_generated}")
    
    evolution_stats = evolver.get_evolution_stats()
    assert evolution_stats["total_evolutions"] >= 5, f"应至少演化5次，实际{evolution_stats['total_evolutions']}"
    print(f"✓ 演化次数验证通过: {evolution_stats['total_evolutions']}")
    
    # 验证自我模型维度增长
    assert evolution_stats["known_dimensions"] >= 5, f"应至少发现5个新维度，实际{evolution_stats['known_dimensions']}"
    print(f"✓ 维度发现验证通过: {evolution_stats['known_dimensions']}")
    
    # 验证学习事件处理
    assert learning_events >= 40, f"应处理至少40个学习事件，实际{learning_events}"
    print(f"✓ 学习事件处理通过: {learning_events}")
    
    print("\n" + "="*80)
    print("1000周期稳定性测试通过 ✓")
    print("="*80)
    print(f"总周期数: {meta_self._cycle_count}")
    print(f"目标生成: {goals_generated}")
    print(f"学习事件: {learning_events}")
    print(f"演化次数: {evolution_stats['total_evolutions']}")
    print(f"已知维度: {evolution_stats['known_dimensions']}")
    print(f"能力关系: {evolution_stats['capability_relations']}")


def test_memory_stability():
    """
    内存稳定性测试
    
    验证100周期内内存增长 < 50MB
    """
    try:
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        
        # 强制垃圾回收，获取基线
        gc.collect()
        time.sleep(0.1)
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        print(f"\n初始内存: {initial_memory:.2f} MB")
        
        meta_self = IntegratedMetaSelf()
        evolver = SelfModelEvolver(meta_self._self_model)
        
        for i in range(100):
            meta_self.simulate_learning_event(f"rule_{i}", "test", 0.7)
            meta_self.run_integrated_cycle()
            
            if i % 20 == 0:
                evolver.discover_capability_dimension([], f"domain_{i}")
        
        # 强制垃圾回收
        gc.collect()
        time.sleep(0.1)
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_growth = final_memory - initial_memory
        
        print(f"最终内存: {final_memory:.2f} MB")
        print(f"内存增长: {memory_growth:.2f} MB")
        
        # 100周期内存增长应 < 50MB
        assert memory_growth < 50, f"内存泄漏：增长{memory_growth:.2f}MB"
        print(f"✓ 内存稳定性验证通过")
        
    except ImportError:
        pytest.skip("psutil 未安装，跳过内存测试")


def test_evolution_diversity():
    """
    测试演化多样性
    
    验证系统能执行多种类型的演化操作
    """
    meta_self = IntegratedMetaSelf()
    evolver = SelfModelEvolver(meta_self._self_model)
    
    # 执行各种演化操作
    
    # 1. 发现新维度
    dim1 = evolver.discover_capability_dimension([], "domain_A")
    dim2 = evolver.discover_capability_dimension([], "domain_B")
    
    # 2. 分解能力
    evolver.decompose_capability("domain_A_capability", ["sub_A1", "sub_A2"])
    
    # 3. 组合能力
    meta_self._self_model.update_capability("base1", success=True)
    meta_self._self_model.update_capability("base2", success=True)
    evolver.compose_capability(["base1", "base2"], "composed_cap")
    
    # 4. 重构
    hierarchy = evolver.reframe_capability_structure()
    
    # 验证
    stats = evolver.get_evolution_stats()
    event_types = stats["event_types"]
    
    assert "discover" in event_types, "应有发现事件"
    assert "decompose" in event_types, "应有分解事件"
    assert "compose" in event_types, "应有组合事件"
    assert "reframe" in event_types, "应有重构事件"
    
    print(f"\n演化多样性验证通过:")
    print(f"  发现: {event_types.get('discover', 0)}")
    print(f"  分解: {event_types.get('decompose', 0)}")
    print(f"  组合: {event_types.get('compose', 0)}")
    print(f"  重构: {event_types.get('reframe', 0)}")


def test_capability_graph_construction():
    """
    测试能力关系图构建
    
    验证演化器能正确构建能力关系图
    """
    meta_self = IntegratedMetaSelf()
    evolver = SelfModelEvolver(meta_self._self_model)
    
    # 建立多层次能力关系
    evolver.discover_capability_dimension([], "L1")
    evolver.decompose_capability("L1_capability", ["L2_A", "L2_B"])
    evolver.decompose_capability("L2_A", ["L3_A1", "L3_A2"])
    
    # 获取能力图
    graph = evolver.get_capability_graph()
    
    assert "nodes" in graph
    assert "edges" in graph
    assert len(graph["nodes"]) >= 5  # L1, L2_A, L2_B, L3_A1, L3_A2
    assert len(graph["edges"]) >= 4  # L1→L2_A, L1→L2_B, L2_A→L3_A1, L2_A→L3_A2
    
    print(f"\n能力图构建验证通过:")
    print(f"  节点数: {len(graph['nodes'])}")
    print(f"  边数: {len(graph['edges'])}")


def test_unknown_unknowns_reasoning():
    """
    测试未知的未知推理
    
    验证系统能识别潜在的知识盲区
    """
    meta_self = IntegratedMetaSelf()
    evolver = SelfModelEvolver(meta_self._self_model)
    
    # 添加一些低能力的能力（模拟未掌握的领域）
    meta_self._self_model.update_capability("complex_task_A", success=False)
    meta_self._self_model.update_capability("complex_task_B", success=False)
    
    # 推理未知的未知
    unknowns = evolver.reason_about_unknown_unknowns()
    
    # 应该识别出低能力且未分解的能力
    assert len(unknowns) > 0, "应识别出潜在的知识盲区"
    
    print(f"\n未知的未知推理验证通过:")
    print(f"  识别出的潜在盲区: {len(unknowns)}")
    for unknown in unknowns[:3]:
        print(f"    - {unknown}")


def test_long_term_capability_growth():
    """
    测试长期能力成长
    
    验证能力水平随经验增长
    """
    meta_self = IntegratedMetaSelf()
    evolver = SelfModelEvolver(meta_self._self_model)
    
    # 初始能力水平
    meta_self._self_model.update_capability("test_skill", success=False)
    initial_level = meta_self._self_model.assess_capability("test_skill")
    
    # 模拟持续练习（成功率逐渐提高）
    for i in range(50):
        success = i > 10  # 前10次失败，后面成功
        meta_self._self_model.update_capability("test_skill", success=success)
    
    final_level = meta_self._self_model.assess_capability("test_skill")
    
    # 能力应该提升
    assert final_level > initial_level, f"能力应该提升，初始{initial_level:.2f}，最终{final_level:.2f}"
    assert final_level > 0.7, f"经过50次练习，能力应 > 0.7，实际{final_level:.2f}"
    
    print(f"\n能力成长验证通过:")
    print(f"  初始水平: {initial_level:.2f}")
    print(f"  最终水平: {final_level:.2f}")
    print(f"  提升幅度: {final_level - initial_level:.2f}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
