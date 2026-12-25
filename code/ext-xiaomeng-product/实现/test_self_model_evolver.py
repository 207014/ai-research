"""
DN-Growth 通用智能 — Self-Model Evolver 测试套件

验证自我模型演化器的核心能力
"""

import pytest
from self_model_evolver import SelfModelEvolver, CapabilityRelation, EvolutionEvent
from self_model import SelfModel


def test_discover_new_capability_dimension():
    """测试发现新能力维度"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 发现新维度
    new_dim = evolver.discover_capability_dimension([], "pattern_recognition")
    
    assert new_dim == "pattern_recognition_capability"
    assert new_dim in evolver._known_dimensions
    assert new_dim in model.capabilities
    
    # 再次发现同一维度应返回 None
    duplicate = evolver.discover_capability_dimension([], "pattern_recognition")
    assert duplicate is None


def test_decompose_capability():
    """测试能力分解"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 先添加父能力
    model.update_capability("file_operations", success=True)
    
    # 分解为子能力
    success = evolver.decompose_capability(
        capability="file_operations",
        sub_capabilities=["read", "write", "search"],
    )
    
    assert success
    assert len(evolver._capability_relations) == 1
    
    relation = evolver._capability_relations[0]
    assert relation.parent == "file_operations"
    assert relation.children == ["read", "write", "search"]
    assert relation.relation_type == "decomposition"
    
    # 子能力应该被初始化
    assert "read" in model.capabilities
    assert "write" in model.capabilities
    assert "search" in model.capabilities


def test_compose_capability():
    """测试能力组合"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 先添加子能力
    model.update_capability("read", success=True)
    model.update_capability("pattern_match", success=True)
    
    # 组合为新能力
    success = evolver.compose_capability(
        sub_capabilities=["read", "pattern_match"],
        new_capability="log_analysis",
    )
    
    assert success
    assert len(evolver._capability_relations) == 1
    
    relation = evolver._capability_relations[0]
    assert relation.parent == "log_analysis"
    assert relation.children == ["read", "pattern_match"]
    assert relation.relation_type == "composition"
    
    # 新能力应该被创建
    assert "log_analysis" in model.capabilities
    
    # 新能力水平应该基于子能力
    level = model.assess_capability("log_analysis")
    assert level > 0.0


def test_reframe_capability_structure():
    """测试重构能力结构"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 建立一些能力关系
    evolver.decompose_capability("A", ["B", "C"])
    evolver.decompose_capability("B", ["D", "E"])
    
    # 重构
    hierarchy = evolver.reframe_capability_structure()
    
    assert "A" in hierarchy
    assert "B" in hierarchy
    assert hierarchy["A"] == ["B", "C"]
    assert hierarchy["B"] == ["D", "E"]


def test_reason_about_unknown_unknowns():
    """测试推理未知的未知"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 添加一些低能力的能力（未分解）
    model.update_capability("complex_task", success=False)
    model.update_capability("complex_task", success=False)
    
    # 推理未知的未知
    unknowns = evolver.reason_about_unknown_unknowns()
    
    # 应该识别出低能力且未分解的能力
    assert len(unknowns) > 0
    assert any("complex_task" in u for u in unknowns)


def test_capability_graph():
    """测试能力关系图"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 建立关系
    evolver.decompose_capability("parent", ["child1", "child2"])
    evolver.compose_capability(["child1", "child2"], "new_parent")
    
    # 获取图
    graph = evolver.get_capability_graph()
    
    assert "nodes" in graph
    assert "edges" in graph
    assert len(graph["nodes"]) > 0
    assert len(graph["edges"]) > 0
    
    # 验证边
    edges = graph["edges"]
    assert any(e["from"] == "parent" and e["to"] == "child1" for e in edges)
    assert any(e["from"] == "parent" and e["to"] == "child2" for e in edges)


def test_evolution_history():
    """测试演化历史记录"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 执行多次演化
    evolver.discover_capability_dimension([], "domain1")
    evolver.decompose_capability("cap1", ["sub1", "sub2"])
    evolver.compose_capability(["sub1", "sub2"], "cap2")
    
    # 检查历史
    assert len(evolver._evolution_history) == 3
    
    # 验证事件类型
    event_types = [e.event_type for e in evolver._evolution_history]
    assert "discover" in event_types
    assert "decompose" in event_types
    assert "compose" in event_types


def test_evolution_stats():
    """测试演化统计"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 执行演化
    evolver.discover_capability_dimension([], "domain1")
    evolver.discover_capability_dimension([], "domain2")
    evolver.decompose_capability("cap1", ["sub1"])
    
    # 获取统计
    stats = evolver.get_evolution_stats()
    
    assert stats["total_evolutions"] == 3
    assert stats["known_dimensions"] >= 2
    assert stats["capability_relations"] == 1
    assert "discover" in stats["event_types"]
    assert stats["event_types"]["discover"] == 2


def test_multiple_decompositions():
    """测试多层次能力分解"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 第一层分解
    evolver.decompose_capability("L1", ["L2_A", "L2_B"])
    
    # 第二层分解
    evolver.decompose_capability("L2_A", ["L3_A1", "L3_A2"])
    evolver.decompose_capability("L2_B", ["L3_B1", "L3_B2"])
    
    assert len(evolver._capability_relations) == 3
    
    # 验证层次结构
    hierarchy = evolver._build_capability_hierarchy()
    assert "L1" in hierarchy
    assert "L2_A" in hierarchy
    assert "L2_B" in hierarchy


def test_evolution_event_metadata():
    """测试演化事件元数据"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 发现新维度
    evolver.discover_capability_dimension([], "test_domain")
    
    # 检查事件
    event = evolver._evolution_history[-1]
    assert event.event_type == "discover"
    assert event.target == "test_domain_capability"
    assert "action" in event.changes
    assert len(event.rationale) > 0
    assert event.timestamp > 0


def test_capability_relation_confidence():
    """测试能力关系置信度"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 分解能力
    evolver.decompose_capability("parent", ["child1", "child2"])
    
    relation = evolver._capability_relations[0]
    assert 0.0 <= relation.confidence <= 1.0
    assert relation.confidence == 0.8  # 默认分解置信度


def test_evolution_idempotency():
    """测试演化的幂等性"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 第一次发现
    dim1 = evolver.discover_capability_dimension([], "domain")
    assert dim1 is not None
    
    # 第二次发现同一域
    dim2 = evolver.discover_capability_dimension([], "domain")
    assert dim2 is None
    
    # 验证只有一个演化事件
    discover_events = [e for e in evolver._evolution_history if e.event_type == "discover"]
    assert len(discover_events) == 1


def test_complex_capability_composition():
    """测试复杂能力组合"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 设置多个基础能力
    for cap in ["A", "B", "C", "D"]:
        model.update_capability(cap, success=True)
    
    # 组合为中间能力
    evolver.compose_capability(["A", "B"], "AB")
    evolver.compose_capability(["C", "D"], "CD")
    
    # 再次组合为高级能力
    evolver.compose_capability(["AB", "CD"], "ABCD")
    
    assert "ABCD" in model.capabilities
    assert len(evolver._capability_relations) == 3


def test_evolution_rationale_quality():
    """测试演化原因的质量"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 执行各种演化
    evolver.discover_capability_dimension([], "domain1")
    evolver.decompose_capability("cap1", ["sub1", "sub2"])
    evolver.compose_capability(["sub1", "sub2"], "cap2")
    evolver.reframe_capability_structure()
    
    # 验证每个事件都有有意义的原因
    for event in evolver._evolution_history:
        assert len(event.rationale) >= 10  # 至少10个字符（包括中文）
        # 验证原因要么包含目标名称，要么是特殊的结构重构事件
        if event.event_type == "reframe":
            assert "capability_structure" in event.target
        else:
            # 对于其他事件，原因应该提供有意义的解释
            assert len(event.rationale) > 10  # 有意义的长度


def test_get_evolution_history():
    """测试获取演化历史"""
    model = SelfModel()
    evolver = SelfModelEvolver(model)
    
    # 执行演化
    evolver.discover_capability_dimension([], "domain1")
    evolver.decompose_capability("cap1", ["sub1"])
    
    # 获取历史
    history = evolver.get_evolution_history()
    
    assert len(history) == 2
    assert all(isinstance(h, dict) for h in history)
    assert all("event_type" in h for h in history)
    assert all("target" in h for h in history)
    assert all("rationale" in h for h in history)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
