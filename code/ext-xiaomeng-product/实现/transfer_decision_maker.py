"""
DN-Growth 通用智能 — Transfer Decision Maker (迁移决策器)

Phase E8: 智能迁移决策

核心职责：决定是否应该迁移某个概念

关键突破：
- 不再盲目迁移所有可迁移概念
- 基于环境兼容性、概念抽象层次、历史经验进行智能决策
- 提供可解释的决策理由

这是从"能迁移"到"智能迁移"的关键一步！
"""

from typing import Dict, Tuple, List, Optional, Any
from dataclasses import dataclass
from concept_graph import AbstractionLevel


@dataclass
class TransferDecision:
    """迁移决策结果"""
    should_transfer: bool
    confidence: float
    reason: str
    decision_factors: Dict[str, float]  # 各维度得分详情


class TransferDecisionMaker:
    """
    迁移决策器
    
    决策维度：
    1. 环境兼容性（40%权重）：状态空间、动作空间、环境特性匹配
    2. 概念抽象层次（30%权重）：L4 > L3 > L2 > L1
    3. 历史经验（20%权重）：查询负面知识库，类似迁移的成败记录
    4. 概念通用性（10%权重）：generality_score、使用频率、适用环境数量
    
    决策阈值：
    - confidence >= 0.6: 迁移
    - confidence < 0.4: 拒绝
    - 0.4 <= confidence < 0.6: 探索模式（谨慎尝试）
    """
    
    def __init__(self, negative_kb=None):
        """
        初始化
        
        参数：
        - negative_kb: 负面知识库（可选，用于查询历史失败）
        """
        self.negative_kb = negative_kb
        
        # 决策权重
        self.weights = {
            "environment_compatibility": 0.40,
            "abstraction_level": 0.30,
            "historical_experience": 0.20,
            "concept_generality": 0.10
        }
        
        # 决策阈值
        self.transfer_threshold = 0.6
        self.reject_threshold = 0.4
    
    def should_transfer(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        source_env_features: Dict,
        target_env_features: Dict
    ) -> Tuple[bool, float, str]:
        """
        决定是否应该迁移某个概念
        
        参数：
        - concept: 来自UnifiedConceptSpace的概念（Dict格式）
        - source_env: 源环境ID
        - target_env: 目标环境ID
        - source_env_features: 源环境特征
        - target_env_features: 目标环境特征
        
        返回：
        - should_transfer: bool - 是否迁移
        - confidence: float - 置信度 (0-1)
        - reason: str - 决策理由
        """
        decision = self.make_decision(
            concept, source_env, target_env,
            source_env_features, target_env_features
        )
        
        return decision.should_transfer, decision.confidence, decision.reason
    
    def make_decision(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        source_env_features: Dict,
        target_env_features: Dict
    ) -> TransferDecision:
        """
        完整决策流程（返回详细决策对象）
        
        参数同should_transfer
        
        返回：
        - TransferDecision: 包含决策详情的对象
        """
        # 1. 评估环境兼容性（40%权重）
        env_score = self._evaluate_environment_compatibility(
            source_env_features, target_env_features
        )
        
        # 2. 评估概念抽象层次（30%权重）
        abstraction_score = self._evaluate_abstraction_level(concept)
        
        # 3. 评估历史经验（20%权重）
        history_score = self._evaluate_historical_experience(
            concept, source_env, target_env
        )
        
        # 4. 评估概念通用性（10%权重）
        generality_score = self._evaluate_concept_generality(concept)
        
        # 5. 综合计算置信度
        confidence = (
            env_score * self.weights["environment_compatibility"] +
            abstraction_score * self.weights["abstraction_level"] +
            history_score * self.weights["historical_experience"] +
            generality_score * self.weights["concept_generality"]
        )
        
        # 6. 做出决策
        should_transfer = confidence >= self.transfer_threshold
        
        # 7. 生成理由
        reason = self._generate_reason(
            confidence, env_score, abstraction_score,
            history_score, generality_score,
            source_env, target_env, concept
        )
        
        # 8. 返回决策
        return TransferDecision(
            should_transfer=should_transfer,
            confidence=confidence,
            reason=reason,
            decision_factors={
                "environment_compatibility": env_score,
                "abstraction_level": abstraction_score,
                "historical_experience": history_score,
                "concept_generality": generality_score
            }
        )
    
    def _evaluate_environment_compatibility(
        self,
        source_features: Dict,
        target_features: Dict
    ) -> float:
        """
        评估环境兼容性（40%权重）
        
        考虑：
        - 状态空间类型匹配
        - 动作空间类型匹配
        - 环境特性匹配
        
        返回：0-1分数
        """
        score = 0.0
        checks = 0
        
        # 1. 状态空间类型匹配（最重要）
        source_state_type = source_features.get("state_space_type", "unknown")
        target_state_type = target_features.get("state_space_type", "unknown")
        
        if source_state_type == target_state_type:
            score += 1.0  # 完全匹配
        elif (source_state_type == "continuous" and target_state_type == "discrete"):
            score += 0.7  # 连续→离散：可以提取高级策略
        elif (source_state_type == "discrete" and target_state_type == "continuous"):
            score += 0.3  # 离散→连续：较难迁移（Phase E7教训）
        elif source_state_type == "hybrid" or target_state_type == "hybrid":
            score += 0.6  # 混合空间：中等兼容
        else:
            score += 0.2  # 未知类型：低兼容
        checks += 1
        
        # 2. 动作空间类型匹配
        source_action_type = source_features.get("action_space_type", "unknown")
        target_action_type = target_features.get("action_space_type", "unknown")
        
        if source_action_type == target_action_type:
            score += 1.0
        elif (source_action_type == "continuous" and target_action_type == "discrete"):
            score += 0.6
        elif (source_action_type == "discrete" and target_action_type == "continuous"):
            score += 0.4
        else:
            score += 0.3
        checks += 1
        
        # 3. 确定性匹配
        source_deterministic = source_features.get("is_deterministic", True)
        target_deterministic = target_features.get("is_deterministic", True)
        
        if source_deterministic == target_deterministic:
            score += 1.0
        else:
            score += 0.5  # 随机性差异可以适应
        checks += 1
        
        # 4. 规划需求匹配
        source_planning = source_features.get("requires_planning", False)
        target_planning = target_features.get("requires_planning", False)
        
        if source_planning == target_planning:
            score += 1.0
        elif source_planning and not target_planning:
            score += 0.8  # 规划能力→简单环境：容易适应
        elif not source_planning and target_planning:
            score += 0.4  # 简单环境→需要规划：较难适应
        checks += 1
        
        # 5. 精确控制需求匹配
        source_control = source_features.get("requires_precise_control", False)
        target_control = target_features.get("requires_precise_control", False)
        
        if source_control == target_control:
            score += 1.0
        elif source_control and not target_control:
            score += 0.9  # 精确控制→粗粒度：容易适应
        elif not source_control and target_control:
            score += 0.2  # 粗粒度→精确控制：很难适应（Phase E7教训）
        checks += 1
        
        # 6. 时间动态匹配
        source_temporal = source_features.get("temporal_dynamics", "static")
        target_temporal = target_features.get("temporal_dynamics", "static")
        
        temporal_map = {"static": 0, "dynamic": 1, "highly_dynamic": 2}
        source_temporal_level = temporal_map.get(source_temporal, 1)
        target_temporal_level = temporal_map.get(target_temporal, 1)
        
        temporal_diff = abs(source_temporal_level - target_temporal_level)
        if temporal_diff == 0:
            score += 1.0
        elif temporal_diff == 1:
            score += 0.7
        else:  # temporal_diff == 2
            score += 0.5
        checks += 1
        
        # 归一化
        return score / checks if checks > 0 else 0.5
    
    def _evaluate_abstraction_level(self, concept: Dict) -> float:
        """
        评估概念抽象层次（30%权重）
        
        规则：
        - L4（元知识）: 1.0 - 最易迁移
        - L3（策略）: 0.8 - 较易迁移
        - L2（模式）: 0.5 - 需谨慎
        - L1（具体经验）: 0.3 - 最难迁移
        - L0（原始观察）: 0.1 - 几乎不可迁移
        
        返回：0-1分数
        """
        abstraction_level = concept.get("abstraction_level")
        
        # 支持字符串和枚举两种格式
        if isinstance(abstraction_level, str):
            level_str = abstraction_level
        elif hasattr(abstraction_level, "value"):
            level_str = abstraction_level.value
        else:
            level_str = "feature"  # 默认L1
        
        level_scores = {
            "meta": 1.0,
            "strategy": 0.8,
            "pattern": 0.5,
            "feature": 0.3,
            "raw": 0.1
        }
        
        return level_scores.get(level_str, 0.5)
    
    def _evaluate_historical_experience(
        self,
        concept: Dict,
        source_env: str,
        target_env: str
    ) -> float:
        """
        评估历史经验（20%权重）
        
        查询负面知识库：
        - 如果类似迁移曾经失败，降低分数
        - 如果类似迁移曾经成功，提高分数
        - 如果没有历史数据，返回中性分数
        
        返回：0-1分数
        """
        if not self.negative_kb:
            return 0.6  # 无历史数据时，中性偏乐观
        
        # 查询类似迁移的历史
        similar_transfers = self.negative_kb.query_similar_transfers(
            concept, source_env, target_env
        )
        
        if not similar_transfers:
            return 0.6  # 无历史数据
        
        # 计算成功率
        success_count = sum(1 for t in similar_transfers if t.get("success", False))
        total_count = len(similar_transfers)
        success_rate = success_count / total_count
        
        # 转换为分数：
        # - 100%成功：1.0
        # - 50%成功：0.5
        # - 0%成功：0.0
        return success_rate
    
    def _evaluate_concept_generality(self, concept: Dict) -> float:
        """
        评估概念通用性（10%权重）
        
        考虑：
        - generality_score
        - 使用频率（从evidence推断）
        - 适用环境数量
        
        返回：0-1分数
        """
        # 1. 直接的通用性分数
        generality_score = concept.get("generality_score", 0.5)
        
        # 2. 从证据推断使用频率
        evidence = concept.get("evidence", [])
        evidence_count = len(evidence)
        frequency_score = min(evidence_count / 10.0, 1.0)  # 10次以上为满分
        
        # 3. 从来源推断适用范围
        sources = concept.get("sources", [])
        source_diversity = len(set(sources)) / 3.0  # 3种来源为满分
        source_score = min(source_diversity, 1.0)
        
        # 综合：70%通用性 + 20%频率 + 10%来源
        return (
            generality_score * 0.7 +
            frequency_score * 0.2 +
            source_score * 0.1
        )
    
    def _generate_reason(
        self,
        confidence: float,
        env_score: float,
        abstraction_score: float,
        history_score: float,
        generality_score: float,
        source_env: str,
        target_env: str,
        concept: Dict
    ) -> str:
        """
        生成可解释的决策理由
        
        返回：人类可读的理由字符串
        """
        concept_name = concept.get("name", "未知概念")
        
        # 决策结果
        if confidence >= self.transfer_threshold:
            decision_text = f"建议迁移 (置信度: {confidence:.2f})"
        elif confidence < self.reject_threshold:
            decision_text = f"不建议迁移 (置信度: {confidence:.2f})"
        else:
            decision_text = f"探索模式 - 谨慎尝试 (置信度: {confidence:.2f})"
        
        # 找出主要支持/反对因素
        factors = {
            "环境兼容性": env_score,
            "抽象层次": abstraction_score,
            "历史经验": history_score,
            "概念通用性": generality_score
        }
        
        sorted_factors = sorted(factors.items(), key=lambda x: x[1], reverse=True)
        best_factor = sorted_factors[0]
        worst_factor = sorted_factors[-1]
        
        # 构建理由
        reason_parts = [
            f"{decision_text}",
            f"概念 '{concept_name}' 从 {source_env} → {target_env}:",
            f"• {best_factor[0]}: {best_factor[1]:.2f} (最强)",
            f"• {worst_factor[0]}: {worst_factor[1]:.2f} (最弱)"
        ]
        
        # 添加关键洞察
        if env_score < 0.4:
            reason_parts.append("⚠ 环境类型差异较大，迁移风险高")
        if abstraction_score >= 0.8:
            reason_parts.append("✓ 高抽象层次概念，易于迁移")
        if history_score < 0.3:
            reason_parts.append("⚠ 类似迁移历史失败率高")
        
        return "\n".join(reason_parts)
    
    def batch_decision(
        self,
        concepts: List[Dict],
        source_env: str,
        target_env: str,
        source_env_features: Dict,
        target_env_features: Dict
    ) -> List[TransferDecision]:
        """
        批量决策
        
        参数：
        - concepts: 概念列表
        - 其他参数同should_transfer
        
        返回：
        - 决策列表
        """
        decisions = []
        
        for concept in concepts:
            decision = self.make_decision(
                concept, source_env, target_env,
                source_env_features, target_env_features
            )
            decisions.append(decision)
        
        return decisions
    
    def get_decision_statistics(
        self,
        decisions: List[TransferDecision]
    ) -> Dict[str, Any]:
        """
        获取决策统计
        
        参数：
        - decisions: 决策列表
        
        返回：
        - 统计信息
        """
        total = len(decisions)
        if total == 0:
            return {
                "total": 0,
                "transfer_count": 0,
                "reject_count": 0,
                "explore_count": 0,
                "average_confidence": 0.0
            }
        
        transfer_count = sum(1 for d in decisions if d.should_transfer)
        reject_count = sum(1 for d in decisions if d.confidence < self.reject_threshold)
        explore_count = total - transfer_count - reject_count
        
        avg_confidence = sum(d.confidence for d in decisions) / total
        
        return {
            "total": total,
            "transfer_count": transfer_count,
            "reject_count": reject_count,
            "explore_count": explore_count,
            "transfer_rate": transfer_count / total,
            "reject_rate": reject_count / total,
            "explore_rate": explore_count / total,
            "average_confidence": avg_confidence
        }


class SimpleNegativeKnowledgeBase:
    """
    简单的负面知识库
    
    存储历史迁移失败记录，用于决策参考
    """
    
    def __init__(self):
        self.transfer_history: List[Dict] = []
    
    def add_transfer_record(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        success: bool,
        performance_change: float
    ):
        """添加迁移记录"""
        self.transfer_history.append({
            "concept_id": concept.get("concept_id", "unknown"),
            "concept_name": concept.get("name", "unknown"),
            "source_env": source_env,
            "target_env": target_env,
            "success": success,
            "performance_change": performance_change,
            "abstraction_level": concept.get("abstraction_level", "unknown"),
            "generality_score": concept.get("generality_score", 0.5)
        })
    
    def query_similar_transfers(
        self,
        concept: Dict,
        source_env: str,
        target_env: str
    ) -> List[Dict]:
        """
        查询类似迁移
        
        匹配条件：
        1. 相同的源环境→目标环境
        2. 相同的抽象层次
        3. 相似的通用性分数
        """
        concept_level = concept.get("abstraction_level", "unknown")
        concept_generality = concept.get("generality_score", 0.5)
        
        similar = []
        
        for record in self.transfer_history:
            # 必须是相同的环境方向
            if record["source_env"] != source_env or record["target_env"] != target_env:
                continue
            
            # 抽象层次匹配
            if record["abstraction_level"] == concept_level:
                similar.append(record)
            # 通用性分数相近（±0.2）
            elif abs(record["generality_score"] - concept_generality) <= 0.2:
                similar.append(record)
        
        return similar
    
    def get_failure_patterns(self) -> List[Dict]:
        """获取失败模式"""
        failures = [r for r in self.transfer_history if not r["success"]]
        return failures
    
    def get_success_patterns(self) -> List[Dict]:
        """获取成功模式"""
        successes = [r for r in self.transfer_history if r["success"]]
        return successes


__all__ = [
    "TransferDecisionMaker",
    "TransferDecision",
    "SimpleNegativeKnowledgeBase"
]
