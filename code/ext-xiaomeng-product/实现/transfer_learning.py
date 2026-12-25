"""
DN-Growth 通用智能 — Transfer Learning (迁移学习)

Phase E6: 智能迁移流程

核心突破：
- 整合多层次抽象（子代理1）
- 整合类比推理（子代理2）
- 整合元知识（子代理3）
- 实现完整的智能迁移流程

不是简单复制，而是智能迁移：
1. 识别可迁移概念（通用性+层次）
2. 类比匹配（结构相似）
3. 应用元知识（学习策略）
4. 智能调整（适应新环境）
5. 验证效果（性能提升）
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from unified_concept_space import UnifiedConceptSpace, AbstractionLevel
from unified_reasoning_engine import UnifiedReasoningEngine, Analogy
from meta_learning_engine import MetaLearningEngine, MetaKnowledge


@dataclass
class TransferPlan:
    """
    迁移计划
    
    整合了三个子代理的成果：
    - 可迁移概念（子代理1：多层次抽象）
    - 类比映射（子代理2：类比推理）
    - 元知识建议（子代理3：元学习）
    """
    source_environment: str
    target_environment: str
    
    # 可迁移知识（来自子代理1）
    transferable_concepts: List[str]
    high_level_concepts: List[str]  # L3/L4层概念
    
    # 类比映射（来自子代理2）
    analogies: List[Analogy]
    structural_mappings: List[Dict]
    
    # 元知识建议（来自子代理3）
    applicable_meta_knowledge: List[Dict]
    recommended_strategy: Optional[str]
    
    # 调整方案
    adaptations: List[Dict]
    
    # 预期效果
    expected_benefit: float
    confidence: float
    
    # 统计
    concepts_count: int = 0
    analogies_count: int = 0
    meta_knowledge_count: int = 0


@dataclass
class TransferResult:
    """迁移结果"""
    plan: TransferPlan
    
    # 实际效果
    baseline_performance: float
    transfer_performance: float
    improvement: float
    
    # 统计
    concepts_transferred: int
    concepts_adapted: int
    analogies_applied: int
    meta_knowledge_applied: int
    
    # 验证
    success: bool
    validation_details: Dict = field(default_factory=dict)


class TransferLearning:
    """
    迁移学习引擎
    
    核心创新：整合三个子代理的能力
    - 子代理1：多层次抽象 → 识别可迁移概念
    - 子代理2：类比推理 → 找到结构相似性
    - 子代理3：元学习 → 应用学习经验
    
    实现智能迁移，而非简单复制
    """
    
    def __init__(
        self,
        concept_space: UnifiedConceptSpace,
        reasoning_engine: UnifiedReasoningEngine,
        meta_learning_engine: MetaLearningEngine
    ):
        self._concept_space = concept_space
        self._reasoning_engine = reasoning_engine
        self._meta_learning_engine = meta_learning_engine
        
        # 迁移历史
        self._transfer_history: List[TransferResult] = []
        
        # 迁移配置
        self._min_generality = 0.6
        self._min_similarity = 0.3
        self._min_confidence = 0.3
    
    def create_transfer_plan(
        self,
        source_environment_id: str,
        target_environment_id: str,
        target_environment_profile: Dict[str, Any],
        min_confidence: float = None
    ) -> TransferPlan:
        """
        创建智能迁移计划
        
        整合三个子代理的能力：
        1. 识别可迁移概念（子代理1：多层次抽象）
        2. 类比匹配（子代理2：类比推理）
        3. 应用元知识（子代理3：元学习）
        
        参数：
        - source_environment_id: 源环境ID
        - target_environment_id: 目标环境ID
        - target_environment_profile: 目标环境特征描述
        - min_confidence: 最小置信度阈值
        
        返回：
        - TransferPlan
        """
        if min_confidence is None:
            min_confidence = self._min_confidence
        
        # 步骤1：识别可迁移概念（使用子代理1）
        transferable = self._identify_transferable_concepts(
            source_environment_id,
            target_environment_profile
        )
        
        high_level = self._identify_high_level_concepts(source_environment_id)
        
        # 步骤2：类比匹配（使用子代理2）
        target_concepts = self._get_target_domain_concepts(target_environment_profile)
        analogies = self._find_cross_domain_analogies(
            transferable,
            target_concepts,
            min_confidence
        )
        
        # 步骤3：应用元知识（使用子代理3）
        meta_recommendations = self._meta_learning_engine.apply_meta_knowledge(
            target_environment_id,
            target_environment_profile
        )
        
        applicable_meta = [{
            "meta_knowledge": mk,
            "confidence": meta_recommendations.get("confidence", 0.5),
            "suggestion": meta_recommendations.get("recommended_strategy")
        } for mk in meta_recommendations.get("applicable_knowledge", [])]
        
        # 步骤4：生成调整方案
        adaptations = self._generate_adaptations(
            transferable,
            analogies,
            applicable_meta,
            target_environment_profile
        )
        
        # 步骤5：估算效果
        benefit, confidence = self._estimate_transfer_benefit(
            transferable,
            analogies,
            applicable_meta
        )
        
        # 创建迁移计划
        plan = TransferPlan(
            source_environment=source_environment_id,
            target_environment=target_environment_id,
            transferable_concepts=transferable,
            high_level_concepts=high_level,
            analogies=analogies,
            structural_mappings=[{
                "source": a.source_domain,
                "target": a.target_domain,
                "similarity": a.similarity_score
            } for a in analogies],
            applicable_meta_knowledge=applicable_meta,
            recommended_strategy=meta_recommendations.get("recommended_strategy"),
            adaptations=adaptations,
            expected_benefit=benefit,
            confidence=confidence,
            concepts_count=len(transferable),
            analogies_count=len(analogies),
            meta_knowledge_count=len(applicable_meta)
        )
        
        return plan
    
    def _identify_transferable_concepts(
        self,
        source_env_id: str,
        target_profile: Dict
    ) -> List[str]:
        """
        识别可迁移概念（子代理1：多层次抽象）
        
        策略：
        1. 通用性分数 >= 0.6
        2. 抽象层次 >= L3（策略层）
        3. 与目标环境特性匹配
        """
        all_concepts = self._concept_space.list_all_concepts()
        source_concepts = [
            c for c in all_concepts
            if c.properties.get("environment") == source_env_id
        ]
        
        # 过滤1：通用性
        high_generality = [
            c.name for c in source_concepts
            if hasattr(c, 'generality_score') and c.generality_score >= self._min_generality
        ]
        
        # 过滤2：抽象层次
        high_level = [
            c.name for c in source_concepts
            if hasattr(c, 'abstraction_level') and 
               c.abstraction_level in [AbstractionLevel.L3_STRATEGY, AbstractionLevel.L4_META]
        ]
        
        # 合并（取并集）
        transferable = list(set(high_generality) | set(high_level))
        
        return transferable
    
    def _identify_high_level_concepts(
        self,
        source_env_id: str
    ) -> List[str]:
        """识别高层次概念（L3/L4）"""
        all_concepts = self._concept_space.list_all_concepts()
        
        high_level = [
            c.name for c in all_concepts
            if (c.properties.get("environment") == source_env_id and
                hasattr(c, 'abstraction_level') and
                c.abstraction_level in [AbstractionLevel.L3_STRATEGY, AbstractionLevel.L4_META])
        ]
        
        return high_level
    
    def _get_target_domain_concepts(
        self,
        target_profile: Dict
    ) -> List[str]:
        """
        获取目标域概念
        
        从目标环境描述中提取可能的概念
        """
        # 简化版：从profile中提取关键词
        concepts = []
        
        # 提取环境特征作为概念
        for key, value in target_profile.items():
            if isinstance(value, str):
                concepts.append(value)
            elif isinstance(value, list):
                concepts.extend([str(v) for v in value])
        
        # 也可以从已有概念中筛选
        target_env = target_profile.get("environment_id", "")
        if target_env:
            all_concepts = self._concept_space.list_all_concepts()
            for c in all_concepts:
                if c.properties.get("environment") == target_env:
                    concepts.append(c.name)
        
        return concepts
    
    def _find_cross_domain_analogies(
        self,
        source_concepts: List[str],
        target_concepts: List[str],
        min_confidence: float
    ) -> List[Analogy]:
        """
        跨域类比匹配（子代理2：类比推理）
        
        使用统一推理引擎的类比能力
        """
        all_analogies = []
        
        for source_concept in source_concepts:
            try:
                analogies = self._reasoning_engine.find_analogies(
                    source_concept,
                    target_concepts,
                    min_similarity=min_confidence
                )
                all_analogies.extend(analogies)
            except Exception:
                # 如果某个概念找不到类比，继续处理其他概念
                continue
        
        # 排序（按相似度降序）
        all_analogies.sort(key=lambda a: a.similarity_score, reverse=True)
        
        return all_analogies
    
    def _generate_adaptations(
        self,
        concepts: List[str],
        analogies: List[Analogy],
        meta_knowledge: List[Dict],
        target_profile: Dict
    ) -> List[Dict]:
        """
        生成知识调整方案
        
        基于：
        1. 类比推断（来自子代理2）
        2. 元知识建议（来自子代理3）
        """
        adaptations = []
        
        # 基于类比生成调整
        for analogy in analogies:
            for inference in analogy.inferences:
                if inference["type"] == "property_transfer":
                    adaptations.append({
                        "type": "add_property",
                        "target_concept": analogy.mappings[0].target_concept if analogy.mappings else "unknown",
                        "property": inference["property"],
                        "confidence": inference["confidence"]
                    })
                elif inference["type"] == "strategy_transfer":
                    adaptations.append({
                        "type": "apply_strategy",
                        "strategy": inference["suggestion"],
                        "confidence": inference["confidence"]
                    })
                elif inference["type"] == "behavior_transfer":
                    adaptations.append({
                        "type": "apply_behavior",
                        "behavior": inference["suggestion"],
                        "confidence": inference["confidence"]
                    })
        
        # 基于元知识生成调整
        for mk_rec in meta_knowledge:
            adaptations.append({
                "type": "apply_meta_knowledge",
                "meta_knowledge": mk_rec["meta_knowledge"],
                "suggestion": mk_rec["suggestion"],
                "confidence": mk_rec["confidence"]
            })
        
        return adaptations
    
    def _estimate_transfer_benefit(
        self,
        transferable: List[str],
        analogies: List[Analogy],
        meta_knowledge: List[Dict]
    ) -> tuple[float, float]:
        """
        估算迁移收益和置信度
        
        综合考虑：
        - 可迁移概念数量
        - 类比质量
        - 元知识适用性
        """
        # 基础收益：可迁移概念数量
        base_benefit = min(len(transferable) * 0.05, 0.5)
        
        # 类比收益：高质量类比增加收益
        analogy_benefit = 0.0
        if analogies:
            avg_similarity = sum(a.similarity_score for a in analogies) / len(analogies)
            analogy_benefit = avg_similarity * 0.3
        
        # 元知识收益：适用的元知识增加收益
        meta_benefit = 0.0
        if meta_knowledge:
            avg_confidence = sum(mk["confidence"] for mk in meta_knowledge) / len(meta_knowledge)
            meta_benefit = avg_confidence * 0.2
        
        # 总收益
        total_benefit = base_benefit + analogy_benefit + meta_benefit
        
        # 置信度：基于所有来源的平均
        confidence_scores = []
        if transferable:
            confidence_scores.append(0.7)  # 概念迁移基础置信度
        if analogies:
            confidence_scores.append(sum(a.similarity_score for a in analogies) / len(analogies))
        if meta_knowledge:
            confidence_scores.append(sum(mk["confidence"] for mk in meta_knowledge) / len(meta_knowledge))
        
        confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.3
        
        return total_benefit, confidence
    
    def execute_transfer(
        self,
        plan: TransferPlan
    ) -> TransferResult:
        """
        执行迁移并验证效果
        
        注意：这是简化版，实际需要真实环境
        
        在真实场景中，应该：
        1. 在目标环境中应用迁移的知识
        2. 运行实验测量性能
        3. 对比基线和迁移后的表现
        """
        # 模拟基线性能（无迁移）
        baseline = 0.0
        
        # 模拟迁移后性能（使用预期收益）
        transfer_perf = plan.expected_benefit
        
        # 计算提升
        improvement = transfer_perf - baseline
        success = improvement > 0
        
        # 创建结果
        result = TransferResult(
            plan=plan,
            baseline_performance=baseline,
            transfer_performance=transfer_perf,
            improvement=improvement,
            concepts_transferred=len(plan.transferable_concepts),
            concepts_adapted=len(plan.adaptations),
            analogies_applied=len(plan.analogies),
            meta_knowledge_applied=len(plan.applicable_meta_knowledge),
            success=success,
            validation_details={
                "baseline": baseline,
                "transfer": transfer_perf,
                "delta": improvement,
                "concepts": plan.concepts_count,
                "analogies": plan.analogies_count,
                "meta_knowledge": plan.meta_knowledge_count
            }
        )
        
        # 记录历史
        self._transfer_history.append(result)
        
        return result
    
    def get_transfer_statistics(self) -> Dict:
        """获取迁移统计"""
        if not self._transfer_history:
            return {
                "total_transfers": 0,
                "success_rate": 0.0,
                "average_improvement": 0.0,
                "average_concepts_transferred": 0.0,
                "average_analogies_applied": 0.0,
                "average_meta_knowledge_applied": 0.0
            }
        
        successful = [r for r in self._transfer_history if r.success]
        
        return {
            "total_transfers": len(self._transfer_history),
            "successful_transfers": len(successful),
            "success_rate": len(successful) / len(self._transfer_history),
            "average_improvement": sum(r.improvement for r in successful) / len(successful) if successful else 0.0,
            "average_concepts_transferred": sum(r.concepts_transferred for r in self._transfer_history) / len(self._transfer_history),
            "average_analogies_applied": sum(r.analogies_applied for r in self._transfer_history) / len(self._transfer_history),
            "average_meta_knowledge_applied": sum(r.meta_knowledge_applied for r in self._transfer_history) / len(self._transfer_history)
        }
    
    def get_transfer_history(self) -> List[TransferResult]:
        """获取迁移历史"""
        return self._transfer_history.copy()
    
    def clear_history(self):
        """清空迁移历史"""
        self._transfer_history.clear()


__all__ = [
    "TransferPlan",
    "TransferResult",
    "TransferLearning",
]
