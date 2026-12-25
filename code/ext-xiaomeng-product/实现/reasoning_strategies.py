"""
推理策略集合（Reasoning Strategies）

统一推理引擎的核心组件：提供多种推理策略

职责：
1. 定义推理策略接口
2. 实现演绎推理（deductive）
3. 实现溯因推理（abductive）
4. 实现类比推理（analogical）
5. 实现因果推理（causal）
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
from unified_concept_space import UnifiedConceptSpace, Concept
from concept_graph import RelationType


@dataclass
class ReasoningResult:
    """推理结果"""
    conclusion: Any                # 结论
    confidence: float              # 置信度
    strategy_used: str             # 使用的策略
    reasoning_path: List[str]      # 推理路径
    evidence: List[Dict]           # 证据


class ReasoningStrategy(ABC):
    """推理策略基类"""
    
    @abstractmethod
    def can_handle(self, query: Dict, context: Dict) -> float:
        """
        判断能否处理该问题
        
        返回：适用度 [0, 1]
        """
        pass
    
    @abstractmethod
    def reason(
        self,
        query: Dict,
        context: Dict,
        concept_space: UnifiedConceptSpace
    ) -> ReasoningResult:
        """执行推理"""
        pass


class DeductiveReasoning(ReasoningStrategy):
    """
    演绎推理：从一般到特殊
    
    例如：
    - 所有A都是B
    - X是A
    - 因此X是B
    """
    
    def can_handle(self, query: Dict, context: Dict) -> float:
        """判断是否适用演绎推理"""
        # 如果问题涉及规则应用，适用演绎
        if query.get("type") == "rule_application":
            return 0.9
        question = str(query.get("question", "")).lower()
        if "if" in question or "如果" in question:
            return 0.7
        return 0.3
    
    def reason(
        self,
        query: Dict,
        context: Dict,
        concept_space: UnifiedConceptSpace
    ) -> ReasoningResult:
        """执行演绎推理"""
        # 简化版：基于IS_A关系的演绎
        
        # 提取主题概念
        subject = query.get("subject")
        if not subject:
            return ReasoningResult(
                conclusion=None,
                confidence=0.0,
                strategy_used="deductive",
                reasoning_path=["缺少主题概念"],
                evidence=[]
            )
        
        # 查找概念
        concept = concept_space.retrieve_concept(subject, mode="exact")
        if not concept:
            return ReasoningResult(
                conclusion=None,
                confidence=0.0,
                strategy_used="deductive",
                reasoning_path=["概念未找到"],
                evidence=[]
            )
        
        # 查找IS_A关系
        related = concept_space.get_related_concepts(
            concept.concept_id,
            relation_type=RelationType.IS_A
        )
        
        if related:
            parent = related[0]
            conclusion = f"{subject} 是 {parent.name}，因此具有 {parent.name} 的属性"
            
            # 获取父类的属性
            parent_props = [k for k in parent.properties.keys() 
                          if k not in ["grounding", "grounded", "source_detail"]]
            
            if parent_props:
                conclusion += f"：{', '.join(parent_props)}"
            
            return ReasoningResult(
                conclusion=conclusion,
                confidence=0.8,
                strategy_used="deductive",
                reasoning_path=[
                    f"找到概念: {subject}",
                    f"发现IS_A关系: {subject} -> {parent.name}",
                    f"应用演绎规则"
                ],
                evidence=[{"type": "relation", "relation": "IS_A", "target": parent.name}]
            )
        
        return ReasoningResult(
            conclusion=f"{subject} 的类别关系未知",
            confidence=0.5,
            strategy_used="deductive",
            reasoning_path=["无IS_A关系"],
            evidence=[]
        )


class AbductiveReasoning(ReasoningStrategy):
    """
    溯因推理：从结果推原因
    
    例如：
    - 观察到X
    - A能解释X
    - 因此可能是A导致了X
    """
    
    def can_handle(self, query: Dict, context: Dict) -> float:
        """判断是否适用溯因推理"""
        if query.get("type") == "explanation":
            return 0.9
        question = str(query.get("question", "")).lower()
        if "why" in question or "为什么" in question or "原因" in question:
            return 0.8
        return 0.2
    
    def reason(
        self,
        query: Dict,
        context: Dict,
        concept_space: UnifiedConceptSpace
    ) -> ReasoningResult:
        """执行溯因推理"""
        # 简化版：基于CAUSES关系的反向查找
        
        observation = query.get("observation") or query.get("effect")
        if not observation:
            return ReasoningResult(
                conclusion=None,
                confidence=0.0,
                strategy_used="abductive",
                reasoning_path=["缺少观察或结果"],
                evidence=[]
            )
        
        # 查找观察/结果概念
        effect_concept = concept_space.retrieve_concept(observation, mode="exact")
        if not effect_concept:
            return ReasoningResult(
                conclusion=f"未找到概念: {observation}",
                confidence=0.0,
                strategy_used="abductive",
                reasoning_path=[],
                evidence=[]
            )
        
        # 反向查找CAUSES关系（找谁导致了这个结果）
        # 需要遍历所有CAUSES关系
        all_causes = []
        for concept in concept_space.list_all_concepts():
            relations = concept_space._graph.get_relations(
                source=concept.concept_id,
                relation_type=RelationType.CAUSES
            )
            for rel in relations:
                if rel.target_concept == effect_concept.concept_id:
                    all_causes.append((concept, rel.strength))
        
        if all_causes:
            # 按强度排序
            all_causes.sort(key=lambda x: x[1], reverse=True)
            best_cause = all_causes[0][0]
            
            conclusion = f"{observation} 的可能原因是 {best_cause.name}"
            
            if len(all_causes) > 1:
                other_causes = [c.name for c, _ in all_causes[1:3]]
                conclusion += f"，其他可能原因：{', '.join(other_causes)}"
            
            return ReasoningResult(
                conclusion=conclusion,
                confidence=0.7,
                strategy_used="abductive",
                reasoning_path=[
                    f"观察: {observation}",
                    "搜索可能的原因（反向CAUSES关系）",
                    f"找到 {len(all_causes)} 个可能原因",
                    f"最可能的原因: {best_cause.name}"
                ],
                evidence=[{"type": "relation", "relation": "CAUSES", "cause": best_cause.name}]
            )
        
        return ReasoningResult(
            conclusion=f"{observation} 的原因未知",
            confidence=0.3,
            strategy_used="abductive",
            reasoning_path=[f"观察: {observation}", "未找到CAUSES关系"],
            evidence=[]
        )


class AnalogicalReasoning(ReasoningStrategy):
    """
    类比推理：从相似情况迁移
    
    例如：
    - A和B相似
    - A有属性X
    - 因此B可能也有属性X
    """
    
    def can_handle(self, query: Dict, context: Dict) -> float:
        """判断是否适用类比推理"""
        if query.get("type") == "analogy":
            return 0.9
        question = str(query.get("question", "")).lower()
        if "similar" in question or "类似" in question or "像" in question:
            return 0.7
        return 0.4
    
    def reason(
        self,
        query: Dict,
        context: Dict,
        concept_space: UnifiedConceptSpace
    ) -> ReasoningResult:
        """执行类比推理"""
        # 简化版：基于SIMILAR_TO关系
        
        source = query.get("source")
        target = query.get("target")
        
        if not source or not target:
            return ReasoningResult(
                conclusion=None,
                confidence=0.0,
                strategy_used="analogical",
                reasoning_path=["缺少源概念或目标概念"],
                evidence=[]
            )
        
        # 查找源概念
        source_concept = concept_space.retrieve_concept(source, mode="exact")
        if not source_concept:
            return ReasoningResult(
                conclusion=f"未找到源概念: {source}",
                confidence=0.0,
                strategy_used="analogical",
                reasoning_path=[],
                evidence=[]
            )
        
        # 查找目标概念
        target_concept = concept_space.retrieve_concept(target, mode="exact")
        if not target_concept:
            return ReasoningResult(
                conclusion=f"未找到目标概念: {target}",
                confidence=0.0,
                strategy_used="analogical",
                reasoning_path=[],
                evidence=[]
            )
        
        # 检查相似关系
        similar_relations = concept_space._graph.get_relations(
            source=source_concept.concept_id,
            relation_type=RelationType.SIMILAR_TO
        )
        
        is_similar = any(
            r.target_concept == target_concept.concept_id
            for r in similar_relations
        )
        
        # 计算相似度
        similarity = concept_space._graph._compute_similarity(source_concept, target_concept)
        
        if is_similar or similarity > 0.5:
            # 迁移属性
            transferable_props = {
                k: v for k, v in source_concept.properties.items()
                if k not in ["grounding", "grounded", "source_detail", "category"]
            }
            
            conclusion = f"{source} 和 {target} 相似（相似度: {similarity:.2f}）"
            
            if transferable_props:
                conclusion += f"，可以迁移属性: {list(transferable_props.keys())}"
            
            return ReasoningResult(
                conclusion=conclusion,
                confidence=0.6 + similarity * 0.2,
                strategy_used="analogical",
                reasoning_path=[
                    f"找到源概念: {source}",
                    f"找到目标概念: {target}",
                    f"计算相似度: {similarity:.2f}",
                    f"识别可迁移属性: {len(transferable_props)}个"
                ],
                evidence=[{"type": "similarity", "score": similarity, "relation": "SIMILAR_TO"}]
            )
        
        return ReasoningResult(
            conclusion=f"{source} 和 {target} 不够相似（相似度: {similarity:.2f}）",
            confidence=0.3,
            strategy_used="analogical",
            reasoning_path=["相似度不足"],
            evidence=[{"type": "similarity", "score": similarity}]
        )


class CausalReasoning(ReasoningStrategy):
    """
    因果推理：理解因果关系
    
    例如：
    - A导致B
    - B导致C
    - 因此A导致C（传递性）
    """
    
    def can_handle(self, query: Dict, context: Dict) -> float:
        """判断是否适用因果推理"""
        if query.get("type") == "causal":
            return 0.9
        # 如果同时有cause和effect，优先使用因果推理
        if query.get("cause") and query.get("effect"):
            return 0.95
        if query.get("cause") or query.get("effect"):
            return 0.85
        question = str(query.get("question", "")).lower()
        if "cause" in question or "导致" in question or "因为" in question or "结果" in question:
            return 0.8
        return 0.3
    
    def reason(
        self,
        query: Dict,
        context: Dict,
        concept_space: UnifiedConceptSpace
    ) -> ReasoningResult:
        """执行因果推理"""
        # 简化版：基于CAUSES关系
        
        cause = query.get("cause")
        effect = query.get("effect")
        
        if cause and not effect:
            # 正向推理：给定原因，推断结果
            cause_concept = concept_space.retrieve_concept(cause, mode="exact")
            if not cause_concept:
                return ReasoningResult(
                    conclusion=f"未找到原因概念: {cause}",
                    confidence=0.0,
                    strategy_used="causal",
                    reasoning_path=[],
                    evidence=[]
                )
            
            # 查找CAUSES关系
            causes_relations = concept_space._graph.get_relations(
                source=cause_concept.concept_id,
                relation_type=RelationType.CAUSES
            )
            
            if causes_relations:
                effects = []
                for r in causes_relations:
                    effect_concept = concept_space._graph.get_concept(r.target_concept)
                    if effect_concept:
                        effects.append((effect_concept.name, r.strength))
                
                # 按强度排序
                effects.sort(key=lambda x: x[1], reverse=True)
                effect_names = [name for name, _ in effects]
                
                conclusion = f"{cause} 会导致: {', '.join(effect_names)}"
                
                return ReasoningResult(
                    conclusion=conclusion,
                    confidence=0.8,
                    strategy_used="causal",
                    reasoning_path=[
                        f"找到原因: {cause}",
                        f"查找CAUSES关系",
                        f"发现 {len(effects)} 个结果"
                    ],
                    evidence=[{"type": "relation", "relation": "CAUSES", "effects": effect_names}]
                )
        
        elif effect and not cause:
            # 反向推理：给定结果，推断原因（类似溯因推理）
            return AbductiveReasoning().reason(
                {"observation": effect},
                context,
                concept_space
            )
        
        elif cause and effect:
            # 验证因果关系是否存在
            cause_concept = concept_space.retrieve_concept(cause, mode="exact")
            effect_concept = concept_space.retrieve_concept(effect, mode="exact")
            
            if not cause_concept or not effect_concept:
                return ReasoningResult(
                    conclusion="无法验证：概念不存在",
                    confidence=0.0,
                    strategy_used="causal",
                    reasoning_path=[],
                    evidence=[]
                )
            
            # 检查直接因果关系
            direct_relations = concept_space._graph.get_relations(
                source=cause_concept.concept_id,
                target=effect_concept.concept_id,
                relation_type=RelationType.CAUSES
            )
            
            if direct_relations:
                return ReasoningResult(
                    conclusion=f"{cause} 直接导致 {effect}",
                    confidence=0.9,
                    strategy_used="causal",
                    reasoning_path=[
                        f"验证因果关系: {cause} -> {effect}",
                        "找到直接CAUSES关系"
                    ],
                    evidence=[{"type": "relation", "relation": "CAUSES", "direct": True}]
                )
            
            # 检查间接因果关系（传递性）
            # 简化版：只检查一层中间节点
            intermediate = concept_space.get_related_concepts(
                cause_concept.concept_id,
                relation_type=RelationType.CAUSES
            )
            
            for inter_concept in intermediate:
                indirect_relations = concept_space._graph.get_relations(
                    source=inter_concept.concept_id,
                    target=effect_concept.concept_id,
                    relation_type=RelationType.CAUSES
                )
                
                if indirect_relations:
                    return ReasoningResult(
                        conclusion=f"{cause} 通过 {inter_concept.name} 间接导致 {effect}",
                        confidence=0.7,
                        strategy_used="causal",
                        reasoning_path=[
                            f"验证因果关系: {cause} -> {effect}",
                            f"未找到直接关系",
                            f"找到间接路径: {cause} -> {inter_concept.name} -> {effect}"
                        ],
                        evidence=[{"type": "relation", "relation": "CAUSES", "indirect": True, "via": inter_concept.name}]
                    )
            
            return ReasoningResult(
                conclusion=f"{cause} 和 {effect} 之间无因果关系",
                confidence=0.6,
                strategy_used="causal",
                reasoning_path=["未找到直接或间接因果关系"],
                evidence=[]
            )
        
        return ReasoningResult(
            conclusion="因果推理需要提供原因或结果",
            confidence=0.0,
            strategy_used="causal",
            reasoning_path=["参数不足"],
            evidence=[]
        )
