"""
统一推理引擎（Unified Reasoning Engine）

DN-Growth 通用智能的革命性组件：自动选择和组合推理策略

核心创新：
1. 不是固定的推理模块，而是统一的推理引擎
2. 根据问题自动选择推理策略
3. 可以组合多种推理策略
4. 元学习：学习哪种策略在哪类问题上有效
5. 结构化类比推理：识别跨域的结构相似性
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from reasoning_strategies import (
    ReasoningStrategy,
    DeductiveReasoning,
    AbductiveReasoning,
    AnalogicalReasoning,
    CausalReasoning,
    ReasoningResult
)
from unified_concept_space import UnifiedConceptSpace


@dataclass
class StructuralMapping:
    """
    结构映射
    
    表示两个概念/模式之间的对应关系
    """
    source_concept: str  # 源概念
    target_concept: str  # 目标概念
    mapping_type: str    # "exact" | "partial" | "abstract"
    confidence: float    # 映射置信度 (0-1)
    
    # 对应关系
    element_mappings: Dict[str, str]  # 元素级映射
    relation_mappings: Dict[str, str]  # 关系级映射
    
    # 支持证据
    evidence: List[Dict]


@dataclass
class Analogy:
    """
    类比结果
    
    表示源域和目标域之间的类比
    """
    source_domain: str
    target_domain: str
    
    # 结构映射
    mappings: List[StructuralMapping]
    
    # 类比质量
    similarity_score: float  # 结构相似度 (0-1)
    transferability_score: float  # 可迁移性 (0-1)
    
    # 推断
    inferences: List[Dict]  # 基于类比的推断


class UnifiedReasoningEngine:
    """
    统一推理引擎
    
    核心职责：
    1. 根据问题自动选择推理策略
    2. 组合多种推理策略
    3. 学习推理策略的有效性（元学习）
    4. 提供统一的推理接口
    """
    
    def __init__(self, concept_space: UnifiedConceptSpace):
        self._concept_space = concept_space
        
        # 推理策略池
        self._strategies: Dict[str, ReasoningStrategy] = {
            "deductive": DeductiveReasoning(),
            "abductive": AbductiveReasoning(),
            "analogical": AnalogicalReasoning(),
            "causal": CausalReasoning(),
        }
        
        # 策略性能追踪（元学习）
        self._strategy_performance: Dict[str, Dict] = {
            name: {"total": 0, "success": 0, "avg_confidence": 0.0}
            for name in self._strategies.keys()
        }
    
    def reason(
        self,
        query: Dict[str, Any],
        context: Dict[str, Any] = None
    ) -> ReasoningResult:
        """
        统一推理接口
        
        参数：
        - query: 查询
          {
              "type": "rule_application" | "explanation" | "analogy" | "causal",
              "question": "具体问题",
              "subject": "主题",
              ...
          }
        - context: 上下文
        
        返回：
        - ReasoningResult
        """
        context = context or {}
        
        # 1. 分析问题类型
        problem_type = self._analyze_problem(query, context)
        
        # 2. 选择推理策略
        selected_strategies = self._select_strategies(query, context)
        
        # 3. 执行推理
        if len(selected_strategies) == 1:
            # 单一策略
            result = self._execute_single_strategy(
                selected_strategies[0],
                query,
                context
            )
        else:
            # 组合策略
            result = self._execute_combined_strategies(
                selected_strategies,
                query,
                context
            )
        
        # 4. 记录性能（元学习）
        self._record_performance(result)
        
        return result
    
    def _analyze_problem(
        self,
        query: Dict,
        context: Dict
    ) -> str:
        """
        分析问题类型
        
        返回：问题类型
        """
        # 简化版：基于query的type字段
        if "type" in query:
            return query["type"]
        
        # 否则基于问题文本
        question = str(query.get("question", "")).lower()
        
        if "if" in question or "应该" in question or "如果" in question:
            return "rule_application"
        elif "why" in question or "为什么" in question or "原因" in question:
            return "explanation"
        elif "similar" in question or "类似" in question or "像" in question:
            return "analogy"
        elif "cause" in question or "导致" in question or "结果" in question:
            return "causal"
        else:
            return "unknown"
    
    def _select_strategies(
        self,
        query: Dict,
        context: Dict
    ) -> List[str]:
        """
        选择推理策略
        
        可以选择多个策略组合
        
        返回：策略名称列表
        """
        # 计算每个策略的适用度
        applicability = {}
        
        for name, strategy in self._strategies.items():
            score = strategy.can_handle(query, context)
            
            # 考虑历史性能
            perf = self._strategy_performance[name]
            if perf["total"] > 0:
                success_rate = perf["success"] / perf["total"]
                score = score * 0.7 + success_rate * 0.3
            
            applicability[name] = score
        
        # 选择最适用的策略
        sorted_strategies = sorted(
            applicability.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # 如果最高分 >= 0.7，使用该策略
        if sorted_strategies[0][1] >= 0.7:
            selected = [sorted_strategies[0][0]]
            
            # 如果第二高分也 >= 0.6，组合使用
            if len(sorted_strategies) > 1 and sorted_strategies[1][1] >= 0.6:
                selected.append(sorted_strategies[1][0])
            
            return selected
        
        # 否则使用默认策略
        return ["deductive"]
    
    def _execute_single_strategy(
        self,
        strategy_name: str,
        query: Dict,
        context: Dict
    ) -> ReasoningResult:
        """执行单一策略"""
        strategy = self._strategies[strategy_name]
        
        return strategy.reason(query, context, self._concept_space)
    
    def _execute_combined_strategies(
        self,
        strategy_names: List[str],
        query: Dict,
        context: Dict
    ) -> ReasoningResult:
        """执行组合策略"""
        results = []
        
        for name in strategy_names:
            strategy = self._strategies[name]
            result = strategy.reason(query, context, self._concept_space)
            results.append(result)
        
        # 整合结果
        return self._integrate_results(results)
    
    def _integrate_results(
        self,
        results: List[ReasoningResult]
    ) -> ReasoningResult:
        """
        整合多个推理结果
        
        简化版：选择置信度最高的
        """
        if not results:
            return ReasoningResult(
                conclusion=None,
                confidence=0.0,
                strategy_used="none",
                reasoning_path=[],
                evidence=[]
            )
        
        # 选择置信度最高的
        best = max(results, key=lambda r: r.confidence)
        
        # 组合推理路径
        combined_path = []
        for r in results:
            combined_path.append(f"[{r.strategy_used}]:")
            combined_path.extend(r.reasoning_path)
        
        # 组合证据
        combined_evidence = []
        for r in results:
            combined_evidence.extend(r.evidence)
        
        # 组合结论
        all_conclusions = [r.conclusion for r in results if r.conclusion]
        
        if len(all_conclusions) > 1:
            combined_conclusion = f"{best.conclusion}\n补充推理: {'; '.join([c for c in all_conclusions if c != best.conclusion])}"
        else:
            combined_conclusion = best.conclusion
        
        return ReasoningResult(
            conclusion=combined_conclusion,
            confidence=best.confidence,
            strategy_used=f"combined({','.join(r.strategy_used for r in results)})",
            reasoning_path=combined_path,
            evidence=combined_evidence
        )
    
    def _record_performance(self, result: ReasoningResult):
        """记录策略性能（元学习）"""
        # 提取策略名称
        strategy_name = result.strategy_used
        
        # 处理组合策略
        if strategy_name.startswith("combined"):
            # 提取各个策略名称
            import re
            matches = re.findall(r'\w+', strategy_name)
            if len(matches) > 1:
                # 跳过"combined"，记录后面的策略
                for name in matches[1:]:
                    if name in self._strategy_performance:
                        self._update_performance(name, result.confidence)
            return
        
        if strategy_name not in self._strategy_performance:
            return
        
        self._update_performance(strategy_name, result.confidence)
    
    def _update_performance(self, strategy_name: str, confidence: float):
        """更新策略性能统计"""
        perf = self._strategy_performance[strategy_name]
        
        # 更新总次数
        perf["total"] += 1
        
        # 更新成功次数（简化：confidence > 0.5视为成功）
        if confidence > 0.5:
            perf["success"] += 1
        
        # 更新平均置信度
        perf["avg_confidence"] = (
            perf["avg_confidence"] * (perf["total"] - 1) + confidence
        ) / perf["total"]
    
    def get_strategy_stats(self) -> Dict:
        """获取策略统计（元学习结果）"""
        stats = {}
        
        for name, perf in self._strategy_performance.items():
            if perf["total"] > 0:
                stats[name] = {
                    "total_uses": perf["total"],
                    "success_rate": perf["success"] / perf["total"],
                    "avg_confidence": perf["avg_confidence"],
                }
            else:
                stats[name] = {
                    "total_uses": 0,
                    "success_rate": 0.0,
                    "avg_confidence": 0.0,
                }
        
        return stats
    
    def explain_reasoning(self, result: ReasoningResult) -> str:
        """解释推理过程"""
        explanation = "=" * 60 + "\n"
        explanation += f"推理策略: {result.strategy_used}\n"
        explanation += f"置信度: {result.confidence:.2f}\n"
        explanation += "=" * 60 + "\n\n"
        
        explanation += "推理路径:\n"
        for i, step in enumerate(result.reasoning_path, 1):
            explanation += f"  {i}. {step}\n"
        
        explanation += f"\n结论:\n  {result.conclusion}\n"
        
        if result.evidence:
            explanation += "\n证据:\n"
            for ev in result.evidence:
                explanation += f"  - {ev}\n"
        
        explanation += "=" * 60 + "\n"
        
        return explanation
    
    def reason_with_explanation(
        self,
        query: Dict[str, Any],
        context: Dict[str, Any] = None
    ) -> tuple:
        """
        推理并返回解释
        
        返回：
        - (result, explanation)
        """
        result = self.reason(query, context)
        explanation = self.explain_reasoning(result)
        
        return result, explanation
    
    def get_available_strategies(self) -> List[str]:
        """获取可用的推理策略列表"""
        return list(self._strategies.keys())
    
    def add_strategy(self, name: str, strategy: ReasoningStrategy):
        """
        添加新的推理策略
        
        参数：
        - name: 策略名称
        - strategy: 策略实例
        """
        self._strategies[name] = strategy
        self._strategy_performance[name] = {
            "total": 0,
            "success": 0,
            "avg_confidence": 0.0
        }
    
    def reset_performance_stats(self):
        """重置性能统计"""
        for name in self._strategy_performance:
            self._strategy_performance[name] = {
                "total": 0,
                "success": 0,
                "avg_confidence": 0.0
            }
    
    # ==================== 类比推理能力 ====================
    
    def find_analogies(
        self,
        source_concept: str,
        target_domain_concepts: List[str],
        min_similarity: float = 0.3
    ) -> List[Analogy]:
        """
        寻找类比
        
        在目标域中寻找与源概念结构相似的概念
        
        例如：
        源概念："Memory中的数值增加策略"
        目标域：2048环境中的所有概念
        结果：找到"合并瓦片策略"（结构相似）
        
        参数：
        - source_concept: 源概念名称
        - target_domain_concepts: 目标域概念列表
        - min_similarity: 最小相似度阈值
        
        返回：
        - 类比列表（按相似度排序）
        """
        analogies = []
        
        source = self._concept_space.retrieve_concept(source_concept, mode="exact")
        if not source:
            return []
        
        # 对每个目标概念计算相似度
        for target_name in target_domain_concepts:
            target = self._concept_space.retrieve_concept(target_name, mode="exact")
            if not target:
                continue
            
            # 计算结构相似度
            similarity = self._compute_structural_similarity(source, target)
            
            if similarity >= min_similarity:
                # 创建映射
                mappings = self._create_structural_mappings(source, target)
                
                # 生成推断
                inferences = self._generate_analogical_inferences(
                    source,
                    target,
                    mappings
                )
                
                # 创建类比
                analogy = Analogy(
                    source_domain=source.properties.get("environment", "unknown"),
                    target_domain=target.properties.get("environment", "unknown"),
                    mappings=mappings,
                    similarity_score=similarity,
                    transferability_score=self._compute_transferability(source, target),
                    inferences=inferences
                )
                
                analogies.append(analogy)
        
        # 按相似度排序
        analogies.sort(key=lambda a: a.similarity_score, reverse=True)
        
        return analogies
    
    def _compute_structural_similarity(
        self,
        concept_a: 'Concept',
        concept_b: 'Concept'
    ) -> float:
        """
        计算结构相似度
        
        不看表面（名称、具体值），看结构：
        - 概念类型相同？
        - 属性数量相近？
        - 关系模式相似？
        - 抽象层次相同？
        """
        similarity = 0.0
        weights = []
        
        # 1. 类型相似性
        type_sim = 0.0
        if concept_a.type == concept_b.type:
            type_sim = 1.0
        weights.append(0.3)
        similarity += 0.3 * type_sim
        
        # 2. 抽象层次相似性（如果有的话）
        level_sim = 0.0
        if hasattr(concept_a, 'abstraction_level') and hasattr(concept_b, 'abstraction_level'):
            if concept_a.abstraction_level == concept_b.abstraction_level:
                level_sim = 1.0
        else:
            # 没有抽象层次信息，给默认分
            level_sim = 0.5
        weights.append(0.2)
        similarity += 0.2 * level_sim
        
        # 3. 属性结构相似性
        attr_sim = self._compare_attribute_structure(
            concept_a.properties,
            concept_b.properties
        )
        weights.append(0.3)
        similarity += 0.3 * attr_sim
        
        # 4. 关系模式相似性
        rel_sim = self._compare_relation_patterns(concept_a.name, concept_b.name)
        weights.append(0.2)
        similarity += 0.2 * rel_sim
        
        return similarity
    
    def _compare_attribute_structure(
        self,
        props_a: Dict,
        props_b: Dict
    ) -> float:
        """
        比较属性结构
        
        不比较具体值，比较结构：
        - 都有"action"属性？
        - 都有"result"属性？
        - 属性数量相近？
        """
        # 过滤内部属性
        internal_keys = {"grounding", "grounded", "source_detail", "environment", "category"}
        
        keys_a = set(k for k in props_a.keys() if k not in internal_keys)
        keys_b = set(k for k in props_b.keys() if k not in internal_keys)
        
        if not keys_a and not keys_b:
            return 1.0
        if not keys_a or not keys_b:
            return 0.0
        
        # 共同的属性键
        common_keys = keys_a & keys_b
        
        # Jaccard相似度
        jaccard = len(common_keys) / len(keys_a | keys_b) if (keys_a | keys_b) else 0.0
        
        return jaccard
    
    def _compare_relation_patterns(
        self,
        concept_a_name: str,
        concept_b_name: str
    ) -> float:
        """
        比较关系模式
        
        比较两个概念的关系结构
        """
        # 获取关系
        rels_a = self._concept_space._graph.get_relations(source=concept_a_name)
        rels_b = self._concept_space._graph.get_relations(source=concept_b_name)
        
        if not rels_a and not rels_b:
            return 1.0
        if not rels_a or not rels_b:
            return 0.0
        
        # 比较关系类型
        types_a = set(r.relation_type for r in rels_a)
        types_b = set(r.relation_type for r in rels_b)
        
        if not types_a and not types_b:
            return 1.0
        
        common_types = types_a & types_b
        all_types = types_a | types_b
        
        return len(common_types) / len(all_types) if all_types else 0.0
    
    def _create_structural_mappings(
        self,
        source: 'Concept',
        target: 'Concept'
    ) -> List[StructuralMapping]:
        """创建结构映射"""
        mappings = []
        
        # 主映射：概念本身
        element_mappings = {}
        relation_mappings = {}
        
        # 过滤内部属性
        internal_keys = {"grounding", "grounded", "source_detail", "environment", "category"}
        
        # 映射属性
        source_keys = [k for k in source.properties.keys() if k not in internal_keys]
        target_keys = [k for k in target.properties.keys() if k not in internal_keys]
        
        for key in source_keys:
            if key in target_keys:
                element_mappings[f"source_{key}"] = f"target_{key}"
        
        # 确定映射类型
        if source.type == target.type:
            mapping_type = "abstract"
        else:
            mapping_type = "partial"
        
        # 计算置信度
        confidence = self._compute_structural_similarity(source, target)
        
        mapping = StructuralMapping(
            source_concept=source.name,
            target_concept=target.name,
            mapping_type=mapping_type,
            confidence=confidence,
            element_mappings=element_mappings,
            relation_mappings=relation_mappings,
            evidence=[{
                "type": "structural_similarity",
                "score": confidence,
                "type_match": source.type == target.type,
                "common_attributes": len(element_mappings)
            }]
        )
        
        mappings.append(mapping)
        
        return mappings
    
    def _generate_analogical_inferences(
        self,
        source: 'Concept',
        target: 'Concept',
        mappings: List[StructuralMapping]
    ) -> List[Dict]:
        """
        基于类比生成推断
        
        如果A像B，且A有属性X，那么推断B可能也有属性X'
        """
        inferences = []
        
        internal_keys = {"grounding", "grounded", "source_detail", "environment", "category"}
        
        # 推断1：属性迁移
        for key, value in source.properties.items():
            if key not in internal_keys and key not in target.properties:
                inferences.append({
                    "type": "property_transfer",
                    "property": key,
                    "expected_value": "similar_to_source",
                    "source_value": value,
                    "confidence": 0.6 * mappings[0].confidence if mappings else 0.3
                })
        
        # 推断2：策略迁移
        if source.type.value == "rule" and target.type.value == "rule":
            inferences.append({
                "type": "strategy_transfer",
                "suggestion": f"Apply strategy from {source.name} to {target.name}",
                "confidence": 0.7 * mappings[0].confidence if mappings else 0.4
            })
        
        # 推断3：行为模式迁移
        if source.type.value == "action" and target.type.value == "action":
            inferences.append({
                "type": "behavior_transfer",
                "suggestion": f"Behavior pattern from {source.name} applicable to {target.name}",
                "confidence": 0.65 * mappings[0].confidence if mappings else 0.35
            })
        
        return inferences
    
    def _compute_transferability(
        self,
        source: 'Concept',
        target: 'Concept'
    ) -> float:
        """
        计算可迁移性
        
        即使结构相似，也不一定能迁移
        取决于抽象层次和通用性
        """
        score = 0.5
        
        # 抽象层次越高，越容易迁移
        if hasattr(source, 'abstraction_level'):
            level_map = {"raw": 0, "feature": 1, "pattern": 2, "strategy": 3, "meta": 4}
            level_value = level_map.get(source.abstraction_level.value, 0)
            score += 0.1 * level_value
        
        # 通用性越高，越容易迁移
        if hasattr(source, 'generality_score'):
            score += 0.3 * source.generality_score
        
        # 类型匹配提高可迁移性
        if source.type == target.type:
            score += 0.1
        
        return min(score, 1.0)
    
    def apply_analogy(
        self,
        analogy: Analogy,
        action: str = "transfer_knowledge"
    ) -> Dict:
        """
        应用类比
        
        将源域的知识迁移到目标域
        """
        result = {
            "action": action,
            "analogy": analogy,
            "transferred_knowledge": [],
            "adaptations": []
        }
        
        # 根据推断创建新知识
        for inference in analogy.inferences:
            if inference["type"] == "strategy_transfer":
                result["transferred_knowledge"].append({
                    "type": "strategy",
                    "content": inference["suggestion"],
                    "confidence": inference["confidence"]
                })
            elif inference["type"] == "property_transfer":
                result["transferred_knowledge"].append({
                    "type": "property",
                    "property": inference["property"],
                    "expected_value": inference["expected_value"],
                    "confidence": inference["confidence"]
                })
            elif inference["type"] == "behavior_transfer":
                result["transferred_knowledge"].append({
                    "type": "behavior",
                    "content": inference["suggestion"],
                    "confidence": inference["confidence"]
                })
        
        # 记录需要的适配
        if analogy.mappings:
            for mapping in analogy.mappings:
                if mapping.mapping_type == "partial":
                    result["adaptations"].append({
                        "reason": "partial_mapping",
                        "details": "Source and target have different types, adaptation needed"
                    })
        
        return result
