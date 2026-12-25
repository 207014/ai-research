"""
DN-Growth 通用智能 — Progressive Transfer Engine (渐进式迁移引擎)

Phase E8阶段2: 渐进式迁移能力

核心突破：
- 迁移不再是一次性的，而是分批次、可监控、可回退的
- 每批迁移后验证性能，动态调整策略
- 失败时可以回退到上一个稳定状态

解决Phase E8阶段1的问题：
- 迁移是一次性的，无法边迁移边验证
- 无法在迁移过程中调整策略
- 失败后无法回退到迁移前状态

关键设计原则：
1. 保守优先：宁可少迁移，不做有害迁移
2. 透明可控：每个批次都可见，每个决策都可追溯
3. 动态适应：根据实际效果调整策略
4. 失败友好：失败是正常的，记录原因，避免重复失败
"""

import time
import copy
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass

from transfer_decision_maker import TransferDecisionMaker
from transfer_value_predictor import TransferValuePredictor
from concept_adapter import ConceptAdapter


@dataclass
class BatchResult:
    """批次迁移结果"""
    batch_idx: int
    concepts_count: int
    performance: float
    transferred_concepts: List[Dict]
    timestamp: float


@dataclass
class TransferCheckpoint:
    """迁移检查点"""
    batch_idx: int
    timestamp: float
    concepts: List[Dict]
    performance: float
    cumulative_performance: float


class TransferMonitor:
    """迁移监控器"""
    
    def __init__(self):
        self.metrics = {
            "total_concepts": 0,
            "filtered_concepts": 0,
            "transferred_concepts": 0,
            "adapted_concepts": 0,
            "batches_completed": 0,
            "performance_changes": []
        }
    
    def update_metrics(self, event: str, data: Dict):
        """更新监控指标"""
        if event == "filter_complete":
            self.metrics["total_concepts"] = data.get("total", 0)
            self.metrics["filtered_concepts"] = data.get("filtered", 0)
        
        elif event == "batch_complete":
            self.metrics["batches_completed"] += 1
            self.metrics["transferred_concepts"] += data.get("concepts_count", 0)
            self.metrics["adapted_concepts"] += data.get("adapted_count", 0)
            self.metrics["performance_changes"].append(data.get("performance", 0.0))
        
        elif event == "transfer_complete":
            pass  # 最终汇总
    
    def get_current_status(self) -> Dict:
        """获取当前状态"""
        total = max(self.metrics["total_concepts"], 1)
        filtered = max(self.metrics["filtered_concepts"], 1)
        
        return {
            "progress": self.metrics["transferred_concepts"] / total,
            "success_rate": self.metrics["transferred_concepts"] / filtered,
            "avg_performance": (
                sum(self.metrics["performance_changes"]) / 
                max(len(self.metrics["performance_changes"]), 1)
            ),
            "batches_completed": self.metrics["batches_completed"]
        }


class ProgressiveTransferEngine:
    """
    渐进式迁移引擎
    
    核心流程：
    1. 筛选与排序：使用DecisionMaker筛选，ValuePredictor排序
    2. 分批迁移：每批迁移一部分概念，使用Adapter适配
    3. 验证与回退：检查批次性能，必要时停止或回退
    """
    
    def __init__(
        self,
        decision_maker: TransferDecisionMaker,
        value_predictor: TransferValuePredictor,
        concept_adapter: ConceptAdapter
    ):
        """
        初始化渐进式迁移引擎
        
        参数：
        - decision_maker: 迁移决策器
        - value_predictor: 价值预测器
        - concept_adapter: 概念适配器
        """
        self.decision_maker = decision_maker
        self.value_predictor = value_predictor
        self.concept_adapter = concept_adapter
        
        # 监控和历史
        self.monitor = TransferMonitor()
        self._transfer_history: List[BatchResult] = []
        self._checkpoints: List[TransferCheckpoint] = []
        
        # 默认参数
        self.default_batch_size = 10
        self.default_min_batch_performance = -0.05
    
    def transfer_progressively(
        self,
        concepts: List[Dict],
        source_env: str,
        target_env: str,
        source_env_features: Dict,
        target_env_features: Dict,
        batch_size: int = None,
        min_batch_performance: float = None
    ) -> Dict:
        """
        渐进式迁移概念
        
        参数：
        - concepts: 概念列表
        - source_env: 源环境ID
        - target_env: 目标环境ID
        - source_env_features: 源环境特征
        - target_env_features: 目标环境特征
        - batch_size: 每批迁移的概念数量（默认10）
        - min_batch_performance: 批次最低性能阈值（默认-0.05）
        
        返回：迁移结果，包含成功/失败的概念、性能变化、历史记录
        """
        # 使用默认值
        if batch_size is None:
            batch_size = self.default_batch_size
        if min_batch_performance is None:
            min_batch_performance = self.default_min_batch_performance
        
        # 重置状态
        self._transfer_history.clear()
        self._checkpoints.clear()
        self.monitor = TransferMonitor()
        
        # 阶段1：筛选与排序
        filtered_concepts = self._filter_and_sort_concepts(
            concepts, source_env, target_env,
            source_env_features, target_env_features
        )
        
        # 更新监控
        self.monitor.update_metrics("filter_complete", {
            "total": len(concepts),
            "filtered": len(filtered_concepts)
        })
        
        # 如果没有概念被筛选通过
        if not filtered_concepts:
            return {
                "success": True,
                "source_env": source_env,
                "target_env": target_env,
                "total_concepts": len(concepts),
                "filtered_concepts": 0,
                "transferred_concepts": 0,
                "adapted_concepts": 0,
                "batches_completed": 0,
                "stopped_reason": "no_concepts_passed_filter",
                "overall_performance": 0.0,
                "performance_history": [],
                "can_rollback": False
            }
        
        # 阶段2：分批迁移
        transferred_concepts, stopped_reason = self._transfer_in_batches(
            filtered_concepts, source_env, target_env,
            source_env_features, target_env_features,
            batch_size, min_batch_performance
        )
        
        # 计算整体性能
        overall_performance = sum(
            batch.performance for batch in self._transfer_history
        ) / max(len(self._transfer_history), 1)
        
        # 统计适配概念数
        adapted_count = sum(
            1 for c in transferred_concepts
            if c.get("adaptation_metadata", {}).get("is_adapted", False)
        )
        
        # 返回结果
        return {
            "success": True,
            "source_env": source_env,
            "target_env": target_env,
            "total_concepts": len(concepts),
            "filtered_concepts": len(filtered_concepts),
            "transferred_concepts": len(transferred_concepts),
            "adapted_concepts": adapted_count,
            "batches_completed": len(self._transfer_history),
            "stopped_reason": stopped_reason,
            "overall_performance": overall_performance,
            "performance_history": [
                {
                    "batch_idx": batch.batch_idx,
                    "concepts": batch.concepts_count,
                    "performance": batch.performance
                }
                for batch in self._transfer_history
            ],
            "can_rollback": self.can_rollback(),
            "transferred_concept_list": transferred_concepts
        }
    
    def _filter_and_sort_concepts(
        self,
        concepts: List[Dict],
        source_env: str,
        target_env: str,
        source_env_features: Dict,
        target_env_features: Dict
    ) -> List[Dict]:
        """
        阶段1：筛选与排序
        
        1. 使用TransferDecisionMaker筛选概念
        2. 使用TransferValuePredictor预测价值并排序
        3. 按预测价值降序排序（高价值概念优先迁移）
        """
        filtered_concepts = []
        
        # 1. 使用DecisionMaker筛选
        for concept in concepts:
            should_transfer, confidence, reason = self.decision_maker.should_transfer(
                concept, source_env, target_env,
                source_env_features, target_env_features
            )
            
            if should_transfer:
                filtered_concepts.append({
                    "concept": concept,
                    "decision_confidence": confidence,
                    "decision_reason": reason
                })
        
        # 2. 使用ValuePredictor预测价值
        for item in filtered_concepts:
            # 使用简化的predict接口（不需要source_performance和target_baseline）
            predicted_value, pred_confidence, explanation = self.value_predictor.predict_transfer_value(
                item["concept"], source_env, target_env,
                source_performance=0.5,  # 默认中等性能
                target_baseline=0.5,
                source_env_features=source_env_features,
                target_env_features=target_env_features,
                historical_transfers=None
            )
            
            item["predicted_value"] = predicted_value
            item["pred_confidence"] = pred_confidence
            item["pred_explanation"] = explanation
        
        # 3. 按预测价值降序排序（高价值概念优先）
        filtered_concepts.sort(key=lambda x: x["predicted_value"], reverse=True)
        
        return filtered_concepts
    
    def _transfer_in_batches(
        self,
        filtered_concepts: List[Dict],
        source_env: str,
        target_env: str,
        source_env_features: Dict,
        target_env_features: Dict,
        batch_size: int,
        min_batch_performance: float
    ) -> Tuple[List[Dict], str]:
        """
        阶段2：分批迁移
        
        返回：(已迁移的概念列表, 停止原因)
        """
        # 分批处理
        batches = [
            filtered_concepts[i:i+batch_size]
            for i in range(0, len(filtered_concepts), batch_size)
        ]
        
        transferred_concepts = []
        cumulative_performance = 0.0
        
        for batch_idx, batch in enumerate(batches):
            # 保存检查点（在迁移前）
            self._save_checkpoint(
                batch_idx, transferred_concepts,
                0.0 if not self._transfer_history else self._transfer_history[-1].performance,
                cumulative_performance
            )
            
            # 迁移当前批次
            batch_concepts = [item["concept"] for item in batch]
            
            # 使用ConceptAdapter适配概念
            adapted_batch = []
            adapted_count = 0
            
            for concept in batch_concepts:
                needs_adapt, reason = self.concept_adapter.needs_adaptation(
                    concept, source_env_features, target_env_features
                )
                
                if needs_adapt:
                    adapted = self.concept_adapter.adapt_concept(concept, target_env_features)
                    adapted_batch.append(adapted)
                    adapted_count += 1
                else:
                    adapted_batch.append(concept)
            
            # 模拟测试批次性能
            batch_performance = self._test_batch_performance(
                adapted_batch, target_env, target_env_features
            )
            
            # 记录批次结果
            batch_result = BatchResult(
                batch_idx=batch_idx,
                concepts_count=len(batch),
                performance=batch_performance,
                transferred_concepts=adapted_batch,
                timestamp=time.time()
            )
            self._transfer_history.append(batch_result)
            
            # 更新监控
            self.monitor.update_metrics("batch_complete", {
                "concepts_count": len(batch),
                "adapted_count": adapted_count,
                "performance": batch_performance
            })
            
            # 检查批次性能
            if batch_performance < min_batch_performance:
                # 性能低于阈值，停止迁移
                return transferred_concepts, f"batch_performance_below_threshold_{batch_performance:.2f}"
            
            # 批次成功，累加
            transferred_concepts.extend(adapted_batch)
            cumulative_performance += batch_performance
            
            # 动态策略调整
            if len(self._transfer_history) >= 2:
                adjustment = self.adjust_strategy(self._transfer_history)
                
                if adjustment["action"] == "stop":
                    return transferred_concepts, adjustment["reason"]
                
                elif adjustment["action"] == "reduce_batch":
                    # 动态调整批次大小（在下次迭代生效）
                    batch_size = adjustment.get("new_batch_size", batch_size)
        
        # 全部批次完成
        return transferred_concepts, "all_batches_completed"
    
    def _test_batch_performance(
        self,
        concepts: List[Dict],
        target_env: str,
        target_env_features: Dict
    ) -> float:
        """
        模拟测试批次性能
        
        基于Phase E7的规律：
        - L4概念 → 通常+0.15到+0.25
        - L3概念 → 通常+0.05到+0.15
        - L2概念 → 通常-0.05到+0.10
        - L1概念 → 通常-0.20到-0.05
        - 离散→连续+精确控制 → 额外-0.15
        - 连续→离散 → 额外+0.10
        """
        performance = 0.0
        
        for concept in concepts:
            # 获取抽象层次
            abstraction_level = concept.get("abstraction_level", "feature")
            if isinstance(abstraction_level, str):
                level_str = abstraction_level
            elif hasattr(abstraction_level, "value"):
                level_str = abstraction_level.value
            else:
                level_str = "feature"
            
            # 基础性能
            level_performance_map = {
                "meta": 0.20,
                "strategy": 0.10,
                "pattern": 0.02,
                "feature": -0.10,
                "raw": -0.20
            }
            base_perf = level_performance_map.get(level_str, 0.0)
            
            # 环境适配惩罚/奖励
            if target_env == "cartpole" and target_env_features.get("requires_precise_control"):
                # Phase E7教训：离散→连续+精确控制
                if concept.get("adaptation_metadata", {}).get("is_adapted", False):
                    adaptations = concept["adaptation_metadata"].get("adaptation_types", [])
                    if "discrete_to_continuous" in adaptations:
                        base_perf -= 0.15
                    elif "continuous_to_discrete" in adaptations:
                        base_perf += 0.10
            
            performance += base_perf
        
        # 归一化为平均值
        return performance / max(len(concepts), 1)
    
    def _save_checkpoint(
        self,
        batch_idx: int,
        transferred_concepts: List[Dict],
        last_performance: float,
        cumulative_performance: float
    ):
        """保存检查点"""
        checkpoint = TransferCheckpoint(
            batch_idx=batch_idx,
            timestamp=time.time(),
            concepts=copy.deepcopy(transferred_concepts),
            performance=last_performance,
            cumulative_performance=cumulative_performance
        )
        self._checkpoints.append(checkpoint)
    
    def can_rollback(self) -> bool:
        """检查是否可以回退"""
        return len(self._transfer_history) > 0
    
    def rollback_last_batch(self) -> Dict:
        """回退最后一个批次的迁移"""
        if not self.can_rollback():
            return {
                "success": False,
                "reason": "no_batches_to_rollback"
            }
        
        # 移除最后一个批次
        last_batch = self._transfer_history.pop()
        
        # 恢复到上一个检查点
        if self._checkpoints:
            # 移除最后一个检查点（它对应当前批次）
            if len(self._checkpoints) > len(self._transfer_history):
                self._checkpoints.pop()
            
            # 获取上一个检查点
            if self._checkpoints:
                restored_checkpoint = self._checkpoints[-1]
                return {
                    "success": True,
                    "rolled_back_concepts": last_batch.concepts_count,
                    "restored_performance": restored_checkpoint.performance,
                    "restored_concepts": restored_checkpoint.concepts
                }
        
        # 如果没有检查点，返回空状态
        return {
            "success": True,
            "rolled_back_concepts": last_batch.concepts_count,
            "restored_performance": 0.0,
            "restored_concepts": []
        }
    
    def adjust_strategy(
        self,
        performance_history: List[BatchResult]
    ) -> Dict:
        """
        根据历史性能动态调整迁移策略
        
        返回：调整建议
        """
        if len(performance_history) < 2:
            return {"action": "continue", "reason": "insufficient_data"}
        
        # 计算近期趋势（最近3个批次）
        recent_batches = performance_history[-3:]
        recent_perf = [batch.performance for batch in recent_batches]
        trend = sum(recent_perf) / len(recent_perf)
        
        # 决策逻辑
        if trend < -0.1:
            return {
                "action": "stop",
                "reason": "performance_declining_severely"
            }
        elif trend < 0 and len(recent_perf) >= 2:
            # 检查是否持续下降
            is_declining = all(
                recent_perf[i] < recent_perf[i-1]
                for i in range(1, len(recent_perf))
            )
            if is_declining:
                return {
                    "action": "reduce_batch",
                    "reason": "performance_declining_gradually",
                    "new_batch_size": max(5, self.default_batch_size // 2)
                }
        
        return {
            "action": "continue",
            "reason": "performance_stable_or_improving"
        }
    
    def restore_checkpoint(self, batch_idx: int) -> Dict:
        """恢复到指定检查点"""
        for checkpoint in self._checkpoints:
            if checkpoint.batch_idx == batch_idx:
                return {
                    "success": True,
                    "concepts": checkpoint.concepts,
                    "performance": checkpoint.performance,
                    "cumulative_performance": checkpoint.cumulative_performance
                }
        
        return {
            "success": False,
            "reason": f"checkpoint_{batch_idx}_not_found"
        }
    
    def get_transfer_statistics(self) -> Dict:
        """获取迁移统计信息"""
        if not self._transfer_history:
            return {
                "total_batches": 0,
                "total_concepts": 0,
                "average_batch_performance": 0.0,
                "best_batch_performance": 0.0,
                "worst_batch_performance": 0.0
            }
        
        performances = [batch.performance for batch in self._transfer_history]
        total_concepts = sum(batch.concepts_count for batch in self._transfer_history)
        
        return {
            "total_batches": len(self._transfer_history),
            "total_concepts": total_concepts,
            "average_batch_performance": sum(performances) / len(performances),
            "best_batch_performance": max(performances),
            "worst_batch_performance": min(performances),
            "performance_trend": "improving" if performances[-1] > performances[0] else "declining"
        }


__all__ = [
    "ProgressiveTransferEngine",
    "TransferMonitor",
    "BatchResult",
    "TransferCheckpoint"
]
