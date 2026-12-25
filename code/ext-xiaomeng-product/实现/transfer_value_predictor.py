"""
DN-Growth 通用智能 — Transfer Value Predictor (迁移价值预测器)

Phase E8: 智能迁移价值预测

核心职责：预测迁移的收益

关键突破：
- 预测迁移后的性能提升（expected_improvement: -1到+1）
- 基于环境相似度、概念通用性、历史数据、负面指标
- 从实际结果学习，持续改进预测准确性

这让系统能够提前判断"值不值得迁移"！
"""

from typing import Dict, Tuple, List, Optional, Any
from dataclasses import dataclass
import math


@dataclass
class TransferValuePrediction:
    """迁移价值预测结果"""
    expected_improvement: float  # -1（极负面）到+1（极正面）
    confidence: float  # 0-1
    explanation: str
    prediction_factors: Dict[str, float]  # 各维度得分详情


class TransferValuePredictor:
    """
    迁移价值预测器
    
    预测依据：
    1. 环境相似度（35%权重）：状态、动作空间相似度，转移动态相似度
    2. 概念通用性（25%权重）：抽象层次、generality_score、跨环境适用性
    3. 历史数据（25%权重）：类似迁移的历史效果，加权平均（越近期权重越高）
    4. 负面指标（15%权重）：是否命中失败模式、环境不兼容程度
    
    预测范围：
    - expected_improvement: -1（严重负迁移）到+1（极大正迁移）
    - confidence: 有足够历史数据时高，否则低
    """
    
    def __init__(self):
        """初始化预测器"""
        # 预测权重
        self.weights = {
            "environment_similarity": 0.35,
            "concept_generality": 0.25,
            "historical_data": 0.25,
            "negative_indicators": 0.15
        }
        
        # 历史预测记录（用于学习）
        self.prediction_history: List[Dict] = []
        
        # 学习参数
        self.learning_rate = 0.1
        self.min_history_for_high_confidence = 3
    
    def predict_transfer_value(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        source_performance: float,
        target_baseline: float,
        source_env_features: Dict,
        target_env_features: Dict,
        historical_transfers: List[Dict] = None
    ) -> Tuple[float, float, str]:
        """
        预测迁移价值
        
        参数：
        - concept: 概念（Dict格式）
        - source_env: 源环境ID
        - target_env: 目标环境ID
        - source_performance: 源环境性能（0-1）
        - target_baseline: 目标环境基线（0-1）
        - source_env_features: 源环境特征
        - target_env_features: 目标环境特征
        - historical_transfers: 历史迁移数据（可选）
        
        返回：
        - expected_improvement: float - 预期性能提升 (-1 到 +1)
        - confidence: float - 预测置信度 (0-1)
        - explanation: str - 预测解释
        """
        prediction = self.predict_full(
            concept, source_env, target_env,
            source_performance, target_baseline,
            source_env_features, target_env_features,
            historical_transfers
        )
        
        return (
            prediction.expected_improvement,
            prediction.confidence,
            prediction.explanation
        )
    
    def predict_full(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        source_performance: float,
        target_baseline: float,
        source_env_features: Dict,
        target_env_features: Dict,
        historical_transfers: List[Dict] = None
    ) -> TransferValuePrediction:
        """
        完整预测流程（返回详细预测对象）
        
        参数同predict_transfer_value
        
        返回：
        - TransferValuePrediction: 包含预测详情的对象
        """
        # 1. 评估环境相似度（35%权重）
        env_similarity = self._evaluate_environment_similarity(
            source_env_features, target_env_features
        )
        
        # 2. 评估概念通用性（25%权重）
        concept_generality = self._evaluate_concept_generality(concept)
        
        # 3. 评估历史数据（25%权重）
        history_score, history_confidence = self._evaluate_historical_data(
            concept, source_env, target_env, historical_transfers
        )
        
        # 4. 评估负面指标（15%权重）
        negative_score = self._evaluate_negative_indicators(
            concept, source_env_features, target_env_features
        )
        
        # 5. 综合预测改进值
        # 将各个分数从0-1范围映射到-1到+1范围
        env_contribution = (env_similarity * 2 - 1) * self.weights["environment_similarity"]
        concept_contribution = (concept_generality * 2 - 1) * self.weights["concept_generality"]
        history_contribution = (history_score * 2 - 1) * self.weights["historical_data"]
        negative_contribution = (negative_score * 2 - 1) * self.weights["negative_indicators"]
        
        expected_improvement = (
            env_contribution +
            concept_contribution +
            history_contribution +
            negative_contribution
        )
        
        # 限制在[-1, 1]范围内
        expected_improvement = max(-1.0, min(1.0, expected_improvement))
        
        # 6. 计算预测置信度
        confidence = self._calculate_confidence(
            env_similarity, concept_generality,
            history_confidence, negative_score,
            historical_transfers
        )
        
        # 7. 生成解释
        explanation = self._generate_explanation(
            expected_improvement, confidence,
            env_similarity, concept_generality,
            history_score, negative_score,
            source_env, target_env, concept
        )
        
        # 8. 返回预测
        return TransferValuePrediction(
            expected_improvement=expected_improvement,
            confidence=confidence,
            explanation=explanation,
            prediction_factors={
                "environment_similarity": env_similarity,
                "concept_generality": concept_generality,
                "historical_data": history_score,
                "negative_indicators": negative_score
            }
        )
    
    def _evaluate_environment_similarity(
        self,
        source_features: Dict,
        target_features: Dict
    ) -> float:
        """
        评估环境相似度（35%权重）
        
        考虑：
        - 状态空间相似度
        - 动作空间相似度
        - 转移动态相似度
        
        返回：0-1分数（越高越相似）
        """
        similarity_scores = []
        
        # 1. 状态空间相似度
        source_state_type = source_features.get("state_space_type", "unknown")
        target_state_type = target_features.get("state_space_type", "unknown")
        
        if source_state_type == target_state_type:
            state_similarity = 1.0
        elif source_state_type == "continuous" and target_state_type == "discrete":
            state_similarity = 0.6  # 连续→离散：可提取高级策略
        elif source_state_type == "discrete" and target_state_type == "continuous":
            state_similarity = 0.3  # 离散→连续：较难（Phase E7教训）
        elif "hybrid" in [source_state_type, target_state_type]:
            state_similarity = 0.5
        else:
            state_similarity = 0.2
        similarity_scores.append(state_similarity)
        
        # 2. 动作空间相似度
        source_action_type = source_features.get("action_space_type", "unknown")
        target_action_type = target_features.get("action_space_type", "unknown")
        
        if source_action_type == target_action_type:
            action_similarity = 1.0
        elif source_action_type == "continuous" and target_action_type == "discrete":
            action_similarity = 0.6
        elif source_action_type == "discrete" and target_action_type == "continuous":
            action_similarity = 0.4
        else:
            action_similarity = 0.3
        similarity_scores.append(action_similarity)
        
        # 3. 维度相似度
        source_state_dim = source_features.get("state_dim", 0)
        target_state_dim = target_features.get("state_dim", 0)
        
        if source_state_dim > 0 and target_state_dim > 0:
            dim_ratio = min(source_state_dim, target_state_dim) / max(source_state_dim, target_state_dim)
            dim_similarity = dim_ratio  # 维度比例
            similarity_scores.append(dim_similarity)
        
        # 4. 确定性相似度
        source_deterministic = source_features.get("is_deterministic", True)
        target_deterministic = target_features.get("is_deterministic", True)
        
        deterministic_similarity = 1.0 if source_deterministic == target_deterministic else 0.6
        similarity_scores.append(deterministic_similarity)
        
        # 5. 时间动态相似度
        source_temporal = source_features.get("temporal_dynamics", "static")
        target_temporal = target_features.get("temporal_dynamics", "static")
        
        temporal_map = {"static": 0, "dynamic": 1, "highly_dynamic": 2}
        source_temporal_level = temporal_map.get(source_temporal, 1)
        target_temporal_level = temporal_map.get(target_temporal, 1)
        
        temporal_diff = abs(source_temporal_level - target_temporal_level)
        temporal_similarity = 1.0 - (temporal_diff / 2.0)
        similarity_scores.append(temporal_similarity)
        
        # 综合相似度
        return sum(similarity_scores) / len(similarity_scores)
    
    def _evaluate_concept_generality(self, concept: Dict) -> float:
        """
        评估概念通用性（25%权重）
        
        考虑：
        - 抽象层次（L4 > L3 > L2 > L1）
        - generality_score
        - 跨环境适用性
        
        返回：0-1分数
        """
        # 1. 抽象层次得分
        abstraction_level = concept.get("abstraction_level")
        
        if isinstance(abstraction_level, str):
            level_str = abstraction_level
        elif hasattr(abstraction_level, "value"):
            level_str = abstraction_level.value
        else:
            level_str = "feature"
        
        level_scores = {
            "meta": 1.0,
            "strategy": 0.8,
            "pattern": 0.5,
            "feature": 0.3,
            "raw": 0.1
        }
        abstraction_score = level_scores.get(level_str, 0.5)
        
        # 2. 通用性分数
        generality_score = concept.get("generality_score", 0.5)
        
        # 3. 跨环境适用性（从子概念数量推断）
        child_concepts = concept.get("child_concepts", [])
        cross_env_score = min(len(child_concepts) / 5.0, 1.0)  # 5个子概念为满分
        
        # 综合：60%抽象 + 30%通用性 + 10%跨环境
        return (
            abstraction_score * 0.6 +
            generality_score * 0.3 +
            cross_env_score * 0.1
        )
    
    def _evaluate_historical_data(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        historical_transfers: List[Dict] = None
    ) -> Tuple[float, float]:
        """
        评估历史数据（25%权重）
        
        考虑：
        - 类似迁移的历史效果
        - 加权平均（越近期权重越高）
        - 至少需要3个历史样本才高置信度
        
        返回：
        - history_score: 0-1分数
        - history_confidence: 置信度
        """
        if not historical_transfers:
            # 无历史数据：中性预测，低置信度
            return 0.5, 0.3
        
        # 过滤相关历史：相同环境方向或相同概念层次
        concept_level = concept.get("abstraction_level", "unknown")
        
        relevant_history = []
        for transfer in historical_transfers:
            # 优先匹配：相同环境方向
            if (transfer.get("source_env") == source_env and
                transfer.get("target_env") == target_env):
                relevant_history.append((transfer, 1.0))  # 高权重
            # 次要匹配：相同抽象层次
            elif transfer.get("abstraction_level") == concept_level:
                relevant_history.append((transfer, 0.6))  # 中等权重
        
        if not relevant_history:
            return 0.5, 0.3
        
        # 计算加权平均（近期权重更高）
        total_weight = 0.0
        weighted_sum = 0.0
        
        for i, (transfer, base_weight) in enumerate(relevant_history):
            # 时间衰减权重：最近的权重1.0，之前的逐渐降低
            time_weight = math.exp(-0.1 * i)
            final_weight = base_weight * time_weight
            
            # 性能变化：-1到+1，映射到0-1
            performance_change = transfer.get("performance_change", 0.0)
            normalized_change = (performance_change + 1.0) / 2.0
            
            weighted_sum += normalized_change * final_weight
            total_weight += final_weight
        
        history_score = weighted_sum / total_weight if total_weight > 0 else 0.5
        
        # 置信度：基于历史样本数量
        history_confidence = min(
            len(relevant_history) / self.min_history_for_high_confidence,
            1.0
        )
        
        return history_score, history_confidence
    
    def _evaluate_negative_indicators(
        self,
        concept: Dict,
        source_features: Dict,
        target_features: Dict
    ) -> float:
        """
        评估负面指标（15%权重）
        
        考虑：
        - 是否命中失败模式
        - 环境不兼容程度
        - 概念-环境不匹配度
        
        返回：0-1分数（越高越好，负面指标越少）
        """
        negative_score = 1.0  # 从满分开始扣分
        
        # 1. 离散→连续+精确控制：Phase E7失败模式
        source_state_type = source_features.get("state_space_type", "unknown")
        target_state_type = target_features.get("state_space_type", "unknown")
        target_precise_control = target_features.get("requires_precise_control", False)
        
        if (source_state_type == "discrete" and
            target_state_type == "continuous" and
            target_precise_control):
            negative_score -= 0.4  # 严重负面模式
        
        # 2. 低抽象层次+环境类型不匹配
        abstraction_level = concept.get("abstraction_level", "feature")
        if isinstance(abstraction_level, str):
            level_str = abstraction_level
        elif hasattr(abstraction_level, "value"):
            level_str = abstraction_level.value
        else:
            level_str = "feature"
        
        if level_str in ["feature", "raw"] and source_state_type != target_state_type:
            negative_score -= 0.3  # 低抽象+环境不匹配
        
        # 3. 通用性过低
        generality = concept.get("generality_score", 0.5)
        if generality < 0.3:
            negative_score -= 0.2  # 过于环境特定
        
        # 4. 规划需求不匹配+低通用性
        source_planning = source_features.get("requires_planning", False)
        target_planning = target_features.get("requires_planning", False)
        
        if not source_planning and target_planning and generality < 0.5:
            negative_score -= 0.2  # 简单环境→复杂环境
        
        # 限制在[0, 1]范围
        return max(0.0, min(1.0, negative_score))
    
    def _calculate_confidence(
        self,
        env_similarity: float,
        concept_generality: float,
        history_confidence: float,
        negative_score: float,
        historical_transfers: List[Dict] = None
    ) -> float:
        """
        计算预测置信度
        
        考虑：
        - 环境相似度高→高置信度
        - 概念通用性高→高置信度
        - 有充足历史数据→高置信度
        - 负面指标少→高置信度
        
        返回：0-1置信度
        """
        # 基础置信度：各因素的几何平均
        base_confidence = (
            env_similarity * 0.3 +
            concept_generality * 0.2 +
            history_confidence * 0.3 +
            negative_score * 0.2
        )
        
        # 历史数据加成
        if historical_transfers and len(historical_transfers) >= self.min_history_for_high_confidence:
            history_bonus = 0.1
        else:
            history_bonus = 0.0
        
        # 高环境相似度加成
        if env_similarity >= 0.8:
            similarity_bonus = 0.1
        else:
            similarity_bonus = 0.0
        
        # 综合置信度
        confidence = base_confidence + history_bonus + similarity_bonus
        
        return max(0.0, min(1.0, confidence))
    
    def _generate_explanation(
        self,
        expected_improvement: float,
        confidence: float,
        env_similarity: float,
        concept_generality: float,
        history_score: float,
        negative_score: float,
        source_env: str,
        target_env: str,
        concept: Dict
    ) -> str:
        """
        生成预测解释
        
        返回：人类可读的解释字符串
        """
        concept_name = concept.get("name", "未知概念")
        
        # 预测结果描述
        if expected_improvement > 0.3:
            result_text = f"预测正迁移 +{expected_improvement:.2f} (置信度: {confidence:.2f})"
            emoji = "✓"
        elif expected_improvement < -0.3:
            result_text = f"⚠ 预测负迁移 {expected_improvement:.2f} (置信度: {confidence:.2f})"
            emoji = "⚠"
        else:
            result_text = f"预测中性迁移 {expected_improvement:+.2f} (置信度: {confidence:.2f})"
            emoji = "~"
        
        # 找出关键因素
        factors = {
            "环境相似度": env_similarity,
            "概念通用性": concept_generality,
            "历史数据": history_score,
            "负面指标": negative_score
        }
        
        sorted_factors = sorted(factors.items(), key=lambda x: x[1], reverse=True)
        
        # 构建解释
        explanation_parts = [
            f"{emoji} {result_text}",
            f"概念 '{concept_name}' 从 {source_env} → {target_env}:",
            ""
        ]
        
        # 列出所有因素
        for factor_name, factor_score in sorted_factors:
            bar = "█" * int(factor_score * 10)
            explanation_parts.append(f"  {factor_name}: {bar} {factor_score:.2f}")
        
        # 添加关键洞察
        explanation_parts.append("")
        if expected_improvement < 0:
            explanation_parts.append("⚠ 警告：预期性能下降")
            if negative_score < 0.6:
                explanation_parts.append("  • 检测到负迁移风险模式")
            if env_similarity < 0.4:
                explanation_parts.append("  • 环境差异过大")
        elif expected_improvement > 0.5:
            explanation_parts.append("✓ 高价值迁移机会")
            if concept_generality > 0.7:
                explanation_parts.append("  • 高通用性概念")
            if env_similarity > 0.7:
                explanation_parts.append("  • 环境高度相似")
        
        if confidence < 0.5:
            explanation_parts.append("ℹ 置信度较低：建议谨慎验证")
        
        return "\n".join(explanation_parts)
    
    def update_from_actual(
        self,
        concept: Dict,
        source_env: str,
        target_env: str,
        predicted_value: float,
        actual_value: float
    ):
        """
        从实际结果学习，更新预测模型
        
        参数：
        - concept: 概念
        - source_env: 源环境
        - target_env: 目标环境
        - predicted_value: 预测值
        - actual_value: 实际值
        """
        # 记录预测误差
        prediction_error = actual_value - predicted_value
        
        # 添加到历史
        self.prediction_history.append({
            "concept_id": concept.get("concept_id", "unknown"),
            "concept_name": concept.get("name", "unknown"),
            "source_env": source_env,
            "target_env": target_env,
            "predicted": predicted_value,
            "actual": actual_value,
            "error": prediction_error,
            "abstraction_level": concept.get("abstraction_level", "unknown"),
            "generality_score": concept.get("generality_score", 0.5)
        })
        
        # 简单学习：调整权重（可选，高级版本）
        # 这里只记录，实际的权重调整可以通过分析prediction_history来实现
    
    def get_prediction_accuracy(self) -> Dict[str, float]:
        """
        获取预测准确性统计
        
        返回：
        - MAE: 平均绝对误差
        - RMSE: 均方根误差
        - correlation: 相关系数（如果有足够样本）
        """
        if not self.prediction_history:
            return {
                "mae": 0.0,
                "rmse": 0.0,
                "count": 0
            }
        
        errors = [abs(h["error"]) for h in self.prediction_history]
        squared_errors = [h["error"] ** 2 for h in self.prediction_history]
        
        mae = sum(errors) / len(errors)
        rmse = math.sqrt(sum(squared_errors) / len(squared_errors))
        
        return {
            "mae": mae,
            "rmse": rmse,
            "count": len(self.prediction_history)
        }


__all__ = [
    "TransferValuePredictor",
    "TransferValuePrediction"
]
