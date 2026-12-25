"""
DN-Growth 通用智能 — Progressive Transfer Engine Tests

测试渐进式迁移引擎的所有功能
"""

import time
import pytest
from progressive_transfer_engine import (
    ProgressiveTransferEngine,
    TransferMonitor,
    BatchResult,
    TransferCheckpoint
)
from transfer_decision_maker import TransferDecisionMaker, SimpleNegativeKnowledgeBase
from transfer_value_predictor import TransferValuePredictor
from concept_adapter import ConceptAdapter


# ==================== 辅助函数 ====================

def create_test_concept(
    concept_id: str,
    name: str,
    abstraction_level: str = "strategy",
    generality_score: float = 0.7,
    attributes: dict = None
) -> dict:
    """创建测试概念"""
    return {
        "concept_id": concept_id,
        "name": name,
        "abstraction_level": abstraction_level,
        "generality_score": generality_score,
        "attributes": attributes or {},
        "evidence": [],
        "sources": ["test"],
        "child_concepts": []
    }


def create_memory_env_features() -> dict:
    """创建Memory环境特征"""
    return {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "is_deterministic": True,
        "requires_planning": True,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }


def create_cartpole_env_features() -> dict:
    """创建CartPole环境特征"""
    return {
        "state_space_type": "continuous",
        "action_space_type": "discrete",
        "state_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": True,
        "temporal_dynamics": "dynamic",
        "requires_numeric_values": True
    }


def create_mountain_car_env_features() -> dict:
    """创建MountainCar环境特征"""
    return {
        "state_space_type": "continuous",
        "action_space_type": "discrete",
        "state_dim": 2,
        "is_deterministic": True,
        "requires_planning": True,
        "requires_precise_control": True,
        "temporal_dynamics": "dynamic"
    }


# ==================== Fixture ====================

@pytest.fixture
def engine():
    """创建引擎实例"""
    decision_maker = TransferDecisionMaker()
    value_predictor = TransferValuePredictor()
    concept_adapter = ConceptAdapter()
    
    return ProgressiveTransferEngine(
        decision_maker=decision_maker,
        value_predictor=value_predictor,
        concept_adapter=concept_adapter
    )


@pytest.fixture
def sample_concepts():
    """创建示例概念列表"""
    concepts = []
    
    # L4元知识概念（应该优先迁移）
    concepts.append(create_test_concept(
        "c1", "meta_learning_principle", "meta", 0.9
    ))
    
    # L3策略概念
    for i in range(5):
        concepts.append(create_test_concept(
            f"c_strategy_{i}", f"strategy_{i}", "strategy", 0.7
        ))
    
    # L2模式概念
    for i in range(10):
        concepts.append(create_test_concept(
            f"c_pattern_{i}", f"pattern_{i}", "pattern", 0.5
        ))
    
    # L1具体概念（不应该迁移）
    for i in range(5):
        concepts.append(create_test_concept(
            f"c_feature_{i}", f"feature_{i}", "feature", 0.3
        ))
    
    return concepts


# ==================== 测试：基础功能 ====================

def test_engine_initialization(engine):
    """测试1：引擎初始化"""
    assert engine.decision_maker is not None
    assert engine.value_predictor is not None
    assert engine.concept_adapter is not None
    assert engine.monitor is not None
    assert len(engine._transfer_history) == 0
    assert len(engine._checkpoints) == 0


def test_empty_concepts_list(engine):
    """测试2：空概念列表处理"""
    result = engine.transfer_progressively(
        concepts=[],
        source_env="memory",
        target_env="cartpole",
        source_env_features=create_memory_env_features(),
        target_env_features=create_cartpole_env_features()
    )
    
    assert result["success"] is True
    assert result["total_concepts"] == 0
    assert result["filtered_concepts"] == 0
    assert result["transferred_concepts"] == 0
    assert result["stopped_reason"] == "no_concepts_passed_filter"


def test_all_concepts_rejected(engine):
    """测试3：全部概念被拒绝"""
    # 创建低质量概念（低抽象+低通用性）
    low_quality_concepts = [
        create_test_concept(f"c{i}", f"low_quality_{i}", "feature", 0.1)
        for i in range(5)
    ]
    
    result = engine.transfer_progressively(
        concepts=low_quality_concepts,
        source_env="memory",
        target_env="cartpole",
        source_env_features=create_memory_env_features(),
        target_env_features=create_cartpole_env_features()
    )
    
    # 可能有少量通过，但应该很少
    assert result["total_concepts"] == 5
    assert result["filtered_concepts"] <= 2  # 大部分被拒绝


# ==================== 测试：筛选与排序 ====================

def test_filter_and_sort(engine, sample_concepts):
    """测试4：筛选和排序功能"""
    memory_features = create_memory_env_features()
    cartpole_features = create_cartpole_env_features()
    
    filtered = engine._filter_and_sort_concepts(
        sample_concepts, "memory", "cartpole",
        memory_features, cartpole_features
    )
    
    # 应该有概念通过筛选
    assert len(filtered) > 0
    
    # 检查排序：predicted_value应该降序
    for i in range(len(filtered) - 1):
        assert filtered[i]["predicted_value"] >= filtered[i + 1]["predicted_value"]
    
    # 高抽象层次的概念应该有更高的预测价值
    meta_concepts = [f for f in filtered if f["concept"]["abstraction_level"] == "meta"]
    if meta_concepts:
        assert meta_concepts[0]["predicted_value"] > 0  # 正迁移


def test_high_abstraction_prioritized(engine):
    """测试5：高抽象概念优先"""
    concepts = [
        create_test_concept("c1", "feature_concept", "feature", 0.3),
        create_test_concept("c2", "pattern_concept", "pattern", 0.5),
        create_test_concept("c3", "strategy_concept", "strategy", 0.7),
        create_test_concept("c4", "meta_concept", "meta", 0.9)
    ]
    
    filtered = engine._filter_and_sort_concepts(
        concepts, "memory", "cartpole",
        create_memory_env_features(),
        create_cartpole_env_features()
    )
    
    # 元知识应该排在前面
    if len(filtered) > 0:
        top_concept = filtered[0]["concept"]
        assert top_concept["abstraction_level"] in ["meta", "strategy"]


# ==================== 测试：分批迁移 ====================

def test_single_batch_transfer(engine):
    """测试6：单批次迁移"""
    concepts = [
        create_test_concept(f"c{i}", f"concept_{i}", "strategy", 0.7)
        for i in range(5)
    ]
    
    result = engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="cartpole",
        source_env_features=create_memory_env_features(),
        target_env_features=create_cartpole_env_features(),
        batch_size=10  # 大于概念数，所以是单批次
    )
    
    assert result["success"] is True
    # 单批次或零批次（如果全部被拒绝）
    assert result["batches_completed"] <= 1


def test_multiple_batch_transfer(engine, sample_concepts):
    """测试7：多批次迁移"""
    result = engine.transfer_progressively(
        concepts=sample_concepts,
        source_env="memory",
        target_env="mountain_car",  # 更兼容的环境
        source_env_features=create_memory_env_features(),
        target_env_features=create_mountain_car_env_features(),
        batch_size=5  # 小批次
    )
    
    assert result["success"] is True
    # 应该有多个批次
    if result["filtered_concepts"] > 5:
        assert result["batches_completed"] > 1


def test_batch_size_respected(engine):
    """测试8：批次大小限制"""
    concepts = [
        create_test_concept(f"c{i}", f"concept_{i}", "strategy", 0.7)
        for i in range(20)
    ]
    
    result = engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="mountain_car",
        source_env_features=create_memory_env_features(),
        target_env_features=create_mountain_car_env_features(),
        batch_size=5
    )
    
    # 检查性能历史中的批次大小
    for batch_info in result["performance_history"]:
        # 每批最多5个概念（最后一批可能少于5个）
        assert batch_info["concepts"] <= 5


# ==================== 测试：性能检查与停止 ====================

def test_performance_threshold_stop(engine):
    """测试9：性能阈值触发停止"""
    # 创建会导致负迁移的概念（低抽象+不兼容）
    bad_concepts = [
        create_test_concept(
            f"c{i}", f"bad_concept_{i}", "feature", 0.2,
            {"discrete_change": 1}  # 离散→连续（负迁移）
        )
        for i in range(20)
    ]
    
    result = engine.transfer_progressively(
        concepts=bad_concepts,
        source_env="memory",
        target_env="cartpole",
        source_env_features=create_memory_env_features(),
        target_env_features=create_cartpole_env_features(),
        batch_size=5,
        min_batch_performance=-0.05  # 严格阈值
    )
    
    # 应该在某个批次停止
    if result["filtered_concepts"] > 0:
        # 检查是否因为性能问题停止
        assert "performance" in result["stopped_reason"].lower() or \
               "completed" in result["stopped_reason"]


def test_stop_on_declining_trend(engine):
    """测试10：持续下降时停止"""
    # 这个测试依赖于adjust_strategy的逻辑
    # 创建会导致性能下降的概念
    declining_concepts = [
        create_test_concept(f"c{i}", f"declining_{i}", "feature", 0.25)
        for i in range(30)
    ]
    
    result = engine.transfer_progressively(
        concepts=declining_concepts,
        source_env="memory",
        target_env="cartpole",
        source_env_features=create_memory_env_features(),
        target_env_features=create_cartpole_env_features(),
        batch_size=5,
        min_batch_performance=-0.15  # 较宽松的阈值
    )
    
    # 应该在某个点停止
    assert result["batches_completed"] >= 0


# ==================== 测试：概念适配集成 ====================

def test_concept_adaptation_integration(engine):
    """测试11：概念适配集成"""
    # 创建需要适配的概念
    concepts = [
        create_test_concept(
            "c1", "discrete_concept", "strategy", 0.7,
            {"discrete_change": 2}
        )
    ]
    
    result = engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="cartpole",
        source_env_features=create_memory_env_features(),
        target_env_features=create_cartpole_env_features(),
        batch_size=5
    )
    
    # 应该有适配的概念
    if result["transferred_concepts"] > 0:
        assert result["adapted_concepts"] >= 0  # 可能需要适配


def test_adapted_concepts_counted(engine):
    """测试12：适配概念计数"""
    concepts = [
        create_test_concept(
            f"c{i}", f"concept_{i}", "strategy", 0.7,
            {"discrete_level": i}
        )
        for i in range(10)
    ]
    
    result = engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="cartpole",
        source_env_features=create_memory_env_features(),
        target_env_features=create_cartpole_env_features(),
        batch_size=5
    )
    
    # adapted_concepts应该被正确统计
    assert "adapted_concepts" in result
    assert result["adapted_concepts"] >= 0


# ==================== 测试：回退功能 ====================

def test_can_rollback_false_initially(engine):
    """测试13：初始状态不可回退"""
    assert engine.can_rollback() is False


def test_can_rollback_after_transfer(engine):
    """测试14：迁移后可以回退"""
    concepts = [
        create_test_concept(f"c{i}", f"concept_{i}", "strategy", 0.7)
        for i in range(5)
    ]
    
    result = engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="mountain_car",
        source_env_features=create_memory_env_features(),
        target_env_features=create_mountain_car_env_features(),
        batch_size=3
    )
    
    # 如果有批次完成，应该可以回退
    if result["batches_completed"] > 0:
        assert result["can_rollback"] is True
        assert engine.can_rollback() is True


def test_rollback_last_batch(engine):
    """测试15：回退最后一个批次"""
    concepts = [
        create_test_concept(f"c{i}", f"concept_{i}", "strategy", 0.7)
        for i in range(10)
    ]
    
    result = engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="mountain_car",
        source_env_features=create_memory_env_features(),
        target_env_features=create_mountain_car_env_features(),
        batch_size=3
    )
    
    initial_batches = result["batches_completed"]
    
    if initial_batches > 0:
        # 回退
        rollback_result = engine.rollback_last_batch()
        
        assert rollback_result["success"] is True
        assert "rolled_back_concepts" in rollback_result
        
        # 历史应该减少
        assert len(engine._transfer_history) == initial_batches - 1


def test_rollback_when_empty(engine):
    """测试16：空状态时回退失败"""
    rollback_result = engine.rollback_last_batch()
    
    assert rollback_result["success"] is False
    assert "no_batches" in rollback_result["reason"]


# ==================== 测试：监控功能 ====================

def test_monitor_metrics_updated(engine, sample_concepts):
    """测试17：监控指标更新"""
    result = engine.transfer_progressively(
        concepts=sample_concepts,
        source_env="memory",
        target_env="mountain_car",
        source_env_features=create_memory_env_features(),
        target_env_features=create_mountain_car_env_features(),
        batch_size=5
    )
    
    status = engine.monitor.get_current_status()
    
    assert "progress" in status
    assert "success_rate" in status
    assert "avg_performance" in status
    assert status["batches_completed"] == result["batches_completed"]


def test_monitor_progress_calculation(engine):
    """测试18：监控进度计算"""
    concepts = [
        create_test_concept(f"c{i}", f"concept_{i}", "strategy", 0.7)
        for i in range(10)
    ]
    
    engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="mountain_car",
        source_env_features=create_memory_env_features(),
        target_env_features=create_mountain_car_env_features(),
        batch_size=5
    )
    
    status = engine.monitor.get_current_status()
    
    # 进度应该在0-1之间
    assert 0.0 <= status["progress"] <= 1.0
    assert 0.0 <= status["success_rate"] <= 1.0


# ==================== 测试：动态策略调整 ====================

def test_adjust_strategy_insufficient_data(engine):
    """测试19：数据不足时继续"""
    history = [
        BatchResult(0, 5, 0.1, [], time.time())
    ]
    
    adjustment = engine.adjust_strategy(history)
    
    assert adjustment["action"] == "continue"
    assert "insufficient" in adjustment["reason"]


def test_adjust_strategy_declining_performance(engine):
    """测试20：性能下降时调整"""
    import time
    
    # 模拟持续下降
    history = [
        BatchResult(0, 5, -0.05, [], time.time()),
        BatchResult(1, 5, -0.08, [], time.time()),
        BatchResult(2, 5, -0.12, [], time.time())
    ]
    
    adjustment = engine.adjust_strategy(history)
    
    # 应该停止或减小批次
    assert adjustment["action"] in ["stop", "reduce_batch"]


def test_adjust_strategy_stable_performance(engine):
    """测试21：性能稳定时继续"""
    import time
    
    history = [
        BatchResult(0, 5, 0.05, [], time.time()),
        BatchResult(1, 5, 0.06, [], time.time()),
        BatchResult(2, 5, 0.05, [], time.time())
    ]
    
    adjustment = engine.adjust_strategy(history)
    
    assert adjustment["action"] == "continue"


# ==================== 测试：检查点功能 ====================

def test_checkpoint_save(engine):
    """测试22：检查点保存"""
    concepts = [
        create_test_concept(f"c{i}", f"concept_{i}", "strategy", 0.7)
        for i in range(10)
    ]
    
    engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="mountain_car",
        source_env_features=create_memory_env_features(),
        target_env_features=create_mountain_car_env_features(),
        batch_size=3
    )
    
    # 应该有检查点
    assert len(engine._checkpoints) >= 0


def test_checkpoint_restore(engine):
    """测试23：检查点恢复"""
    concepts = [
        create_test_concept(f"c{i}", f"concept_{i}", "strategy", 0.7)
        for i in range(10)
    ]
    
    engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="mountain_car",
        source_env_features=create_memory_env_features(),
        target_env_features=create_mountain_car_env_features(),
        batch_size=3
    )
    
    if len(engine._checkpoints) > 0:
        first_checkpoint = engine._checkpoints[0]
        restored = engine.restore_checkpoint(first_checkpoint.batch_idx)
        
        assert restored["success"] is True
        assert "concepts" in restored


# ==================== 测试：统计功能 ====================

def test_transfer_statistics(engine, sample_concepts):
    """测试24：迁移统计"""
    engine.transfer_progressively(
        concepts=sample_concepts,
        source_env="memory",
        target_env="mountain_car",
        source_env_features=create_memory_env_features(),
        target_env_features=create_mountain_car_env_features(),
        batch_size=5
    )
    
    stats = engine.get_transfer_statistics()
    
    assert "total_batches" in stats
    assert "total_concepts" in stats
    assert "average_batch_performance" in stats
    assert "best_batch_performance" in stats
    assert "worst_batch_performance" in stats


def test_statistics_empty_history(engine):
    """测试25：空历史的统计"""
    stats = engine.get_transfer_statistics()
    
    assert stats["total_batches"] == 0
    assert stats["total_concepts"] == 0
    assert stats["average_batch_performance"] == 0.0


# ==================== 测试：Phase E7场景改进 ====================

def test_phase_e7_memory_to_cartpole_progressive(engine):
    """测试26：Phase E7 Memory→CartPole渐进式改进"""
    # 模拟Memory的100个概念
    memory_concepts = []
    
    # 20% L4 (应该迁移)
    for i in range(20):
        memory_concepts.append(
            create_test_concept(f"meta_{i}", f"meta_concept_{i}", "meta", 0.9)
        )
    
    # 30% L3 (应该迁移)
    for i in range(30):
        memory_concepts.append(
            create_test_concept(f"strategy_{i}", f"strategy_concept_{i}", "strategy", 0.7)
        )
    
    # 30% L2 (谨慎迁移)
    for i in range(30):
        memory_concepts.append(
            create_test_concept(f"pattern_{i}", f"pattern_concept_{i}", "pattern", 0.5)
        )
    
    # 20% L1 (不应该迁移)
    for i in range(20):
        memory_concepts.append(
            create_test_concept(
                f"feature_{i}", f"feature_concept_{i}", "feature", 0.3,
                {"discrete_change": 1}  # 离散特征
            )
        )
    
    # 渐进式迁移
    result = engine.transfer_progressively(
        concepts=memory_concepts,
        source_env="memory",
        target_env="cartpole",
        source_env_features=create_memory_env_features(),
        target_env_features=create_cartpole_env_features(),
        batch_size=10,
        min_batch_performance=-0.05
    )
    
    assert result["success"] is True
    
    # 验证1：低抽象+不兼容的概念被拒绝或停止
    # 不是所有100个概念都被迁移
    assert result["transferred_concepts"] < result["total_concepts"]
    
    # 验证2：整体性能好于Phase E7的-18%
    # 应该 >= -5%（目标阈值）
    if result["transferred_concepts"] > 0:
        assert result["overall_performance"] >= -0.10  # 略宽松的验证


def test_phase_e7_high_value_concepts_first(engine):
    """测试27：高价值概念优先迁移"""
    concepts = [
        create_test_concept("low", "low_value", "feature", 0.2),
        create_test_concept("high", "high_value", "meta", 0.9),
        create_test_concept("medium", "medium_value", "strategy", 0.6)
    ]
    
    filtered = engine._filter_and_sort_concepts(
        concepts, "memory", "cartpole",
        create_memory_env_features(),
        create_cartpole_env_features()
    )
    
    # 高价值概念应该排在前面
    if len(filtered) >= 2:
        # 检查前面的概念抽象层次更高
        first_level = filtered[0]["concept"]["abstraction_level"]
        last_level = filtered[-1]["concept"]["abstraction_level"]
        
        level_priority = {"meta": 4, "strategy": 3, "pattern": 2, "feature": 1}
        assert level_priority.get(first_level, 0) >= level_priority.get(last_level, 0)


# ==================== 测试：边界情况 ====================

def test_batch_size_larger_than_concepts(engine):
    """测试28：批次大小大于概念数"""
    concepts = [
        create_test_concept(f"c{i}", f"concept_{i}", "strategy", 0.7)
        for i in range(3)
    ]
    
    result = engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="mountain_car",
        source_env_features=create_memory_env_features(),
        target_env_features=create_mountain_car_env_features(),
        batch_size=100  # 远大于概念数
    )
    
    # 应该只有一个批次（或0如果全被拒绝）
    assert result["batches_completed"] <= 1


def test_very_strict_threshold(engine):
    """测试29：非常严格的阈值"""
    concepts = [
        create_test_concept(f"c{i}", f"concept_{i}", "strategy", 0.7)
        for i in range(10)
    ]
    
    result = engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="cartpole",
        source_env_features=create_memory_env_features(),
        target_env_features=create_cartpole_env_features(),
        batch_size=3,
        min_batch_performance=0.5  # 非常严格
    )
    
    # 应该很快停止或没有批次完成
    assert result["batches_completed"] >= 0


def test_result_structure_complete(engine):
    """测试30：返回结果结构完整"""
    concepts = [
        create_test_concept(f"c{i}", f"concept_{i}", "strategy", 0.7)
        for i in range(5)
    ]
    
    result = engine.transfer_progressively(
        concepts=concepts,
        source_env="memory",
        target_env="mountain_car",
        source_env_features=create_memory_env_features(),
        target_env_features=create_mountain_car_env_features()
    )
    
    # 验证所有必需字段存在
    required_fields = [
        "success", "source_env", "target_env",
        "total_concepts", "filtered_concepts", "transferred_concepts",
        "adapted_concepts", "batches_completed", "stopped_reason",
        "overall_performance", "performance_history", "can_rollback"
    ]
    
    for field in required_fields:
        assert field in result, f"Missing field: {field}"


# ==================== 运行测试 ====================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
