"""
DN-Growth 通用智能 — Meta-Learning Engine (元学习引擎)

Phase E3: 学习如何学习

核心突破：
- 不只是"学习规律"
- 而是"学习学习策略、优化学习方法"

追踪每次学习的效率，识别最优策略
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum
import time


class LearningStrategy(Enum):
    """学习策略类型"""
    TRIAL_ERROR = "trial_error"      # 试错
    INFERENCE = "inference"          # 推理
    IMITATION = "imitation"          # 模仿
    EXPLORATION = "exploration"      # 探索
    EXPLOITATION = "exploitation"    # 利用


class MetaKnowledgeType(Enum):
    """元知识类型"""
    LEARNING_STRATEGY = "learning_strategy"        # 学习策略知识
    EXPLORATION_POLICY = "exploration_policy"      # 探索策略知识
    ENVIRONMENT_PROPERTY = "environment_property"  # 环境特性知识
    UNIVERSAL_PRINCIPLE = "universal_principle"    # 通用原则知识


@dataclass
class MetaKnowledge:
    """
    元知识：可迁移的学习知识
    
    例如：
    - "在稀疏奖励环境，探索策略效率高"
    - "确定性环境适合推理策略"
    """
    name: str
    type: MetaKnowledgeType
    description: str
    applicability_conditions: Dict[str, Any]
    expected_benefits: Dict[str, float]
    evidence: List[Dict] = field(default_factory=list)
    generality_score: float = 0.5
    validation_count: int = 0
    success_rate: float = 0.0


@dataclass
class LearningEpisode:
    """学习episode"""
    episode_id: str
    environment_id: str
    strategy_used: LearningStrategy
    actions_count: int
    rules_learned: int
    time_spent: float
    success: bool
    efficiency: float                # 学习效率（规律数/时间）
    environment_properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyPerformance:
    """策略表现"""
    strategy: LearningStrategy
    total_episodes: int
    success_rate: float
    avg_efficiency: float
    best_for_domains: List[str]     # 最适合的领域


class MetaLearningEngine:
    """
    元学习引擎：学习如何学习
    
    核心能力：
    1. 追踪每次学习的效率
    2. 识别不同策略在不同任务上的表现
    3. 提取高效学习的模式
    4. 主动选择最优学习策略
    5. 提取和应用元知识（新增）
    """
    
    def __init__(self):
        self._learning_episodes: List[LearningEpisode] = []
        self._max_episodes = 200
        
        # 策略表现追踪
        self._strategy_performance: Dict[LearningStrategy, StrategyPerformance] = {}
        
        # 领域-策略映射
        self._domain_strategy_map: Dict[str, LearningStrategy] = {}
        
        # 元知识库（新增）
        self._meta_knowledge: Dict[str, MetaKnowledge] = {}
        self._meta_knowledge_counter = 0
    
    def record_learning_episode(
        self,
        episode_id: str,
        environment_id: str,
        strategy_used: LearningStrategy,
        actions_count: int,
        rules_learned: int,
        time_spent: float,
        success: bool,
        environment_properties: Optional[Dict[str, Any]] = None,
    ):
        """
        记录一次学习episode
        
        这是元学习的原始数据
        """
        # 计算效率
        efficiency = rules_learned / max(time_spent, 0.001) if success else 0.0
        
        episode = LearningEpisode(
            episode_id=episode_id,
            environment_id=environment_id,
            strategy_used=strategy_used,
            actions_count=actions_count,
            rules_learned=rules_learned,
            time_spent=time_spent,
            success=success,
            efficiency=efficiency,
            environment_properties=environment_properties or {},
        )
        
        self._learning_episodes.append(episode)
        if len(self._learning_episodes) > self._max_episodes:
            self._learning_episodes = self._learning_episodes[-self._max_episodes:]
        
        # 更新策略表现
        self._update_strategy_performance(episode)
        
        # 更新领域-策略映射
        self._update_domain_strategy_map(episode)
        
        # 尝试提取元知识（新增）
        if len(self._learning_episodes) >= 10:
            self._try_extract_meta_knowledge()
    
    def _update_strategy_performance(self, episode: LearningEpisode):
        """更新策略表现统计"""
        strategy = episode.strategy_used
        
        if strategy not in self._strategy_performance:
            self._strategy_performance[strategy] = StrategyPerformance(
                strategy=strategy,
                total_episodes=0,
                success_rate=0.0,
                avg_efficiency=0.0,
                best_for_domains=[],
            )
        
        perf = self._strategy_performance[strategy]
        
        # 更新统计（指数移动平均）
        alpha = 0.2
        perf.total_episodes += 1
        perf.success_rate = perf.success_rate * (1 - alpha) + (1.0 if episode.success else 0.0) * alpha
        perf.avg_efficiency = perf.avg_efficiency * (1 - alpha) + episode.efficiency * alpha
    
    def _update_domain_strategy_map(self, episode: LearningEpisode):
        """更新领域到最佳策略的映射"""
        if not episode.success:
            return
        
        domain = episode.environment_id
        strategy = episode.strategy_used
        
        # 如果是该领域第一次成功，或效率更高，更新映射
        if domain not in self._domain_strategy_map:
            self._domain_strategy_map[domain] = strategy
        else:
            # 比较效率
            current_strategy = self._domain_strategy_map[domain]
            current_perf = self._strategy_performance.get(current_strategy)
            new_perf = self._strategy_performance.get(strategy)
            
            if new_perf and current_perf:
                if new_perf.avg_efficiency > current_perf.avg_efficiency * 1.2:  # 至少提升20%
                    self._domain_strategy_map[domain] = strategy
    
    def recommend_strategy(
        self,
        environment_id: str,
        current_context: Dict,
    ) -> LearningStrategy:
        """
        推荐最优学习策略
        
        这是元学习的核心输出
        """
        # 如果有该领域的历史记录，使用已知最佳策略
        if environment_id in self._domain_strategy_map:
            return self._domain_strategy_map[environment_id]
        
        # 否则，选择全局表现最好的策略
        if self._strategy_performance:
            best_strategy = max(
                self._strategy_performance.values(),
                key=lambda p: p.avg_efficiency
            )
            return best_strategy.strategy
        
        # 默认：试错
        return LearningStrategy.TRIAL_ERROR
    
    def get_strategy_comparison(self) -> Dict[LearningStrategy, float]:
        """获取策略效率对比"""
        return {
            strategy: perf.avg_efficiency
            for strategy, perf in self._strategy_performance.items()
        }
    
    def get_learning_efficiency_improvement(self, window: int = 20) -> float:
        """
        计算学习效率的提升
        
        对比最早window个episode和最近window个episode
        """
        if len(self._learning_episodes) < window * 2:
            return 0.0
        
        early = self._learning_episodes[:window]
        recent = self._learning_episodes[-window:]
        
        early_avg = sum(e.efficiency for e in early) / len(early)
        recent_avg = sum(e.efficiency for e in recent) / len(recent)
        
        if early_avg == 0:
            return 0.0
        
        improvement = (recent_avg - early_avg) / early_avg
        return improvement
    
    def get_meta_learning_stats(self) -> Dict:
        """获取元学习统计"""
        return {
            "total_episodes": len(self._learning_episodes),
            "strategies_tried": len(self._strategy_performance),
            "domains_learned": len(self._domain_strategy_map),
            "efficiency_improvement": self.get_learning_efficiency_improvement(),
            "best_strategy": max(
                self._strategy_performance.values(),
                key=lambda p: p.avg_efficiency
            ).strategy.value if self._strategy_performance else None,
        }
    
    def get_strategy_performance(self, strategy: LearningStrategy) -> Optional[StrategyPerformance]:
        """获取某策略的表现"""
        return self._strategy_performance.get(strategy)
    
    def get_all_episodes(self) -> List[LearningEpisode]:
        """获取所有学习episodes"""
        return self._learning_episodes.copy()
    
    def get_episodes_by_strategy(self, strategy: LearningStrategy) -> List[LearningEpisode]:
        """获取使用特定策略的episodes"""
        return [e for e in self._learning_episodes if e.strategy_used == strategy]
    
    def get_episodes_by_domain(self, environment_id: str) -> List[LearningEpisode]:
        """获取特定领域的episodes"""
        return [e for e in self._learning_episodes if e.environment_id == environment_id]
    
    # ============================================================================
    # 元知识提取和应用（新增核心功能）
    # ============================================================================
    
    def _try_extract_meta_knowledge(self):
        """
        尝试从学习历史中提取元知识
        
        每10个episodes触发一次
        """
        if len(self._learning_episodes) % 10 != 0:
            return
        
        # 提取4类元知识
        self._extract_learning_strategy_knowledge()
        self._extract_exploration_policy_knowledge()
        self._extract_environment_property_knowledge()
        self._extract_universal_principle_knowledge()
    
    def _extract_learning_strategy_knowledge(self):
        """提取学习策略类元知识"""
        # 识别：某策略在某类环境下特别有效
        for strategy, perf in self._strategy_performance.items():
            if perf.total_episodes < 5:
                continue
            
            # 如果某策略成功率高且效率高
            if perf.success_rate > 0.7 and perf.avg_efficiency > 0.3:
                # 分析该策略适用的环境特征
                episodes = self.get_episodes_by_strategy(strategy)
                successful = [e for e in episodes if e.success]
                
                # 提取共同环境属性
                common_props = self._find_common_properties(successful)
                
                if common_props:
                    knowledge_name = f"strategy_{strategy.value}_effective"
                    if knowledge_name not in self._meta_knowledge:
                        self._meta_knowledge[knowledge_name] = MetaKnowledge(
                            name=knowledge_name,
                            type=MetaKnowledgeType.LEARNING_STRATEGY,
                            description=f"{strategy.value}策略在特定条件下效率高",
                            applicability_conditions=common_props,
                            expected_benefits={"efficiency": perf.avg_efficiency},
                            generality_score=0.6,
                        )
    
    def _extract_exploration_policy_knowledge(self):
        """提取探索策略类元知识"""
        # 识别：高探索策略在早期有益
        exploration_episodes = self.get_episodes_by_strategy(LearningStrategy.EXPLORATION)
        if len(exploration_episodes) < 5:
            return
        
        # 计算探索策略的平均效率
        avg_efficiency = sum(e.efficiency for e in exploration_episodes) / len(exploration_episodes)
        
        if avg_efficiency > 0.25:
            knowledge_name = "high_exploration_early_beneficial"
            if knowledge_name not in self._meta_knowledge:
                self._meta_knowledge[knowledge_name] = MetaKnowledge(
                    name=knowledge_name,
                    type=MetaKnowledgeType.EXPLORATION_POLICY,
                    description="早期高探索率有益于学习",
                    applicability_conditions={"phase": "early", "unknown_ratio": ">0.5"},
                    expected_benefits={"efficiency": avg_efficiency},
                    generality_score=0.8,
                )
    
    def _extract_environment_property_knowledge(self):
        """提取环境特性类元知识"""
        # 识别：确定性环境适合推理策略
        inference_episodes = self.get_episodes_by_strategy(LearningStrategy.INFERENCE)
        if len(inference_episodes) < 5:
            return
        
        # 检查推理策略在哪些环境特别有效
        deterministic_episodes = [
            e for e in inference_episodes 
            if e.environment_properties.get("deterministic", False) and e.success
        ]
        
        if len(deterministic_episodes) >= 3:
            success_rate = len(deterministic_episodes) / max(len(inference_episodes), 1)
            if success_rate > 0.6:
                knowledge_name = "deterministic_env_inference_effective"
                if knowledge_name not in self._meta_knowledge:
                    self._meta_knowledge[knowledge_name] = MetaKnowledge(
                        name=knowledge_name,
                        type=MetaKnowledgeType.ENVIRONMENT_PROPERTY,
                        description="确定性环境适合推理策略",
                        applicability_conditions={"deterministic": True},
                        expected_benefits={"success_rate": success_rate},
                        generality_score=0.7,
                    )
    
    def _extract_universal_principle_knowledge(self):
        """提取通用原则类元知识"""
        # 识别：学习有收益递减规律
        if len(self._learning_episodes) < 40:
            return
        
        improvement = self.get_learning_efficiency_improvement(window=20)
        
        # 如果学习效率提升明显，说明元学习有效
        if improvement > 0.3:
            knowledge_name = "learning_has_diminishing_returns"
            if knowledge_name not in self._meta_knowledge:
                self._meta_knowledge[knowledge_name] = MetaKnowledge(
                    name=knowledge_name,
                    type=MetaKnowledgeType.UNIVERSAL_PRINCIPLE,
                    description="学习效率随经验提升，但有收益递减",
                    applicability_conditions={},
                    expected_benefits={"efficiency_improvement": improvement},
                    generality_score=0.9,
                )
    
    def _find_common_properties(self, episodes: List[LearningEpisode]) -> Dict[str, Any]:
        """找出episodes的共同环境属性"""
        if not episodes:
            return {}
        
        # 收集所有属性
        all_keys = set()
        for e in episodes:
            all_keys.update(e.environment_properties.keys())
        
        common_props = {}
        for key in all_keys:
            # 统计该属性的出现频率
            values = [e.environment_properties.get(key) for e in episodes if key in e.environment_properties]
            if len(values) >= len(episodes) * 0.7:  # 至少70%的episodes有该属性
                # 取最常见值
                if values:
                    most_common = max(set(values), key=values.count)
                    common_props[key] = most_common
        
        return common_props
    
    def extract_meta_knowledge(self) -> List[MetaKnowledge]:
        """
        手动触发元知识提取
        
        返回所有提取的元知识
        """
        self._try_extract_meta_knowledge()
        return list(self._meta_knowledge.values())
    
    def apply_meta_knowledge(
        self, 
        target_environment_id: str, 
        target_properties: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        将元知识应用到新环境
        
        返回应用建议
        """
        recommendations = {
            "recommended_strategy": None,
            "expected_efficiency": 0.0,
            "applicable_knowledge": [],
            "confidence": 0.0,
        }
        
        # 找到适用的元知识
        applicable_knowledge = []
        for mk in self._meta_knowledge.values():
            if self._is_knowledge_applicable(mk, target_properties):
                applicable_knowledge.append(mk)
        
        if not applicable_knowledge:
            # 没有适用的元知识，使用默认推荐
            recommendations["recommended_strategy"] = self.recommend_strategy(target_environment_id, {})
            recommendations["confidence"] = 0.3
            return recommendations
        
        # 根据元知识推荐策略
        strategy_scores = {}
        for mk in applicable_knowledge:
            # 从元知识中提取策略建议
            if mk.type == MetaKnowledgeType.LEARNING_STRATEGY:
                # 解析策略名
                for strategy in LearningStrategy:
                    if strategy.value in mk.name:
                        score = mk.expected_benefits.get("efficiency", 0) * mk.generality_score
                        strategy_scores[strategy] = strategy_scores.get(strategy, 0) + score
            
            recommendations["applicable_knowledge"].append({
                "name": mk.name,
                "description": mk.description,
                "generality": mk.generality_score,
            })
        
        # 选择得分最高的策略
        if strategy_scores:
            best_strategy = max(strategy_scores.items(), key=lambda x: x[1])
            recommendations["recommended_strategy"] = best_strategy[0]
            recommendations["expected_efficiency"] = best_strategy[1]
            recommendations["confidence"] = min(best_strategy[1], 0.9)
        else:
            # 使用通用推荐
            recommendations["recommended_strategy"] = self.recommend_strategy(target_environment_id, {})
            recommendations["confidence"] = 0.5
        
        return recommendations
    
    def _is_knowledge_applicable(
        self, 
        knowledge: MetaKnowledge, 
        target_properties: Dict[str, Any]
    ) -> bool:
        """判断元知识是否适用于目标环境"""
        if not knowledge.applicability_conditions:
            # 通用知识，总是适用
            return knowledge.type == MetaKnowledgeType.UNIVERSAL_PRINCIPLE
        
        # 检查条件是否满足
        for key, expected_value in knowledge.applicability_conditions.items():
            if key not in target_properties:
                return False
            
            actual_value = target_properties[key]
            
            # 处理不同类型的条件
            if isinstance(expected_value, str) and expected_value.startswith(">"):
                # 大于条件
                threshold = float(expected_value[1:])
                if not (isinstance(actual_value, (int, float)) and actual_value > threshold):
                    return False
            elif isinstance(expected_value, str) and expected_value.startswith("<"):
                # 小于条件
                threshold = float(expected_value[1:])
                if not (isinstance(actual_value, (int, float)) and actual_value < threshold):
                    return False
            else:
                # 相等条件
                if actual_value != expected_value:
                    return False
        
        return True
    
    def get_meta_knowledge_summary(self) -> Dict[str, Any]:
        """获取元知识摘要"""
        knowledge_by_type = {}
        for mk in self._meta_knowledge.values():
            type_name = mk.type.value
            if type_name not in knowledge_by_type:
                knowledge_by_type[type_name] = []
            knowledge_by_type[type_name].append({
                "name": mk.name,
                "description": mk.description,
                "generality": mk.generality_score,
            })
        
        return {
            "total_meta_knowledge": len(self._meta_knowledge),
            "knowledge_by_type": knowledge_by_type,
            "learning_episodes": len(self._learning_episodes),
        }
    
    def get_all_meta_knowledge(self) -> List[MetaKnowledge]:
        """获取所有元知识"""
        return list(self._meta_knowledge.values())


__all__ = [
    "LearningStrategy",
    "MetaKnowledgeType",
    "LearningEpisode",
    "StrategyPerformance",
    "MetaKnowledge",
    "MetaLearningEngine",
]
