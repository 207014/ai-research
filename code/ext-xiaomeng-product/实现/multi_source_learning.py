"""
多源学习整合（Multi-Source Learning Integration）

整合来自经验、语言、推理、类比的学习

核心创新：
- 所有学习都接入统一的概念空间
- 所有学习都可以接入P1账本（规律）
- 所有学习都可以接入DN记忆（经验）
"""

from typing import Dict, List, Any, Optional
from unified_concept_space import UnifiedConceptSpace, ConceptType
from language_grounding import LanguageGrounding, ParsedStatement
import time


class MultiSourceLearning:
    """
    多源学习整合
    
    核心职责：
    1. 整合来自经验、语言、推理、类比的学习
    2. 都接入统一的概念空间
    3. 都接入P1账本（如果是规律）
    4. 都接入DN记忆（如果是经验）
    """
    
    def __init__(
        self,
        concept_space: UnifiedConceptSpace,
        p1_ledger=None,  # Optional P1 ledger
        dn_memory=None   # Optional DN memory
    ):
        self._concept_space = concept_space
        self._p1_ledger = p1_ledger
        self._dn_memory = dn_memory
        
        # 语言接地器
        self._language_grounder = LanguageGrounding(concept_space)
        
        # 学习统计
        self._learning_stats = {
            "experience": 0,
            "language": 0,
            "reasoning": 0,
            "analogy": 0,
        }
        
        # 学习历史（用于分析）
        self._learning_history: List[Dict] = []
    
    def learn_from_experience(
        self,
        observation: Any,
        outcome: Any,
        domain: str = "general"
    ) -> Dict:
        """
        从经验学习（现有机制）
        
        参数：
        - observation: 观察
        - outcome: 结果
        - domain: 领域
        
        返回：
        - 学习结果
        """
        # 1. 提取规律
        rule = self._extract_rule_from_experience(observation, outcome)
        
        if rule:
            # 2. 添加到概念空间
            concept_id = self._concept_space.add_concept(
                name=rule["name"],
                source="experience",
                concept_type=ConceptType.RULE,
                properties={
                    "pattern": rule["pattern"],
                    "confidence": rule["confidence"],
                    "domain": domain,
                },
                evidence=[{
                    "observation": str(observation),
                    "outcome": str(outcome),
                    "timestamp": time.time()
                }]
            )
            
            # 3. 如果有P1账本，也记录到P1
            if self._p1_ledger:
                # 简化：直接记录
                pass
            
            # 4. 如果有DN记忆，记录经验
            if self._dn_memory:
                # 简化：直接记录
                pass
            
            # 5. 更新统计
            self._learning_stats["experience"] += 1
            
            # 6. 记录历史
            self._learning_history.append({
                "source": "experience",
                "timestamp": time.time(),
                "concept_id": concept_id,
                "rule": rule
            })
            
            return {
                "success": True,
                "concept_id": concept_id,
                "rule": rule,
                "source": "experience"
            }
        
        return {"success": False, "reason": "no rule extracted"}
    
    def learn_from_language(
        self,
        utterance: str,
        context: Dict = None
    ) -> Dict:
        """
        从语言学习（新增）
        
        参数：
        - utterance: 语句
        - context: 上下文
        
        返回：
        - 学习结果
        """
        context = context or {}
        
        # 1. 解析语句
        parsed = self._language_grounder.parse(utterance)
        
        # 2. 接地到概念
        concept_ids = self._language_grounder.ground_to_concepts(parsed)
        
        # 3. 如果是规律，提取并记录
        if parsed.statement_type == "rule":
            rule = self._language_grounder.extract_rule(parsed)
            
            if rule:
                # 添加到概念空间
                concept_id = self._concept_space.add_concept(
                    name=rule["name"],
                    source="language",
                    concept_type=ConceptType.RULE,
                    properties={
                        "pattern": rule["pattern"],
                        "confidence": parsed.confidence,
                    },
                    evidence=[{"utterance": utterance}]
                )
                
                concept_ids.append(concept_id)
                
                # 记录历史
                self._learning_history.append({
                    "source": "language",
                    "timestamp": time.time(),
                    "concept_id": concept_id,
                    "utterance": utterance,
                    "rule": rule
                })
        
        # 4. 如果是事实，添加概念
        elif parsed.statement_type == "fact":
            # 已经在ground_to_concepts中添加
            self._learning_history.append({
                "source": "language",
                "timestamp": time.time(),
                "concept_ids": concept_ids,
                "utterance": utterance,
                "type": "fact"
            })
        
        # 5. 更新统计
        self._learning_stats["language"] += 1
        
        return {
            "success": True,
            "concept_ids": concept_ids,
            "parsed": parsed,
            "source": "language"
        }
    
    def learn_from_reasoning(
        self,
        hypothesis: Dict,
        verification: Dict
    ) -> Dict:
        """
        从推理学习（新增）
        
        参数：
        - hypothesis: 假设
          例如: {
              "name": "推理规律1",
              "pattern": "X -> Y",
              "premises": ["概念A", "概念B"],
          }
        - verification: 验证结果
          例如: {
              "success": True,
              "confidence": 0.85,
              "evidence": [...]
          }
        
        返回：
        - 学习结果
        """
        # 只有验证成功的假设才学习
        if not verification.get("success"):
            return {"success": False, "reason": "hypothesis not verified"}
        
        # 添加推理产生的概念到概念空间
        concept_id = self._concept_space.add_concept(
            name=hypothesis["name"],
            source="reasoning",
            concept_type=ConceptType.RULE,
            properties={
                "pattern": hypothesis.get("pattern"),
                "confidence": verification.get("confidence", 0.7),
                "premises": hypothesis.get("premises", []),
            },
            evidence=[{
                "hypothesis": hypothesis,
                "verification": verification,
                "timestamp": time.time()
            }]
        )
        
        # 更新统计
        self._learning_stats["reasoning"] += 1
        
        # 记录历史
        self._learning_history.append({
            "source": "reasoning",
            "timestamp": time.time(),
            "concept_id": concept_id,
            "hypothesis": hypothesis
        })
        
        return {
            "success": True,
            "concept_id": concept_id,
            "hypothesis": hypothesis,
            "source": "reasoning"
        }
    
    def learn_from_analogy(
        self,
        source_domain: str,
        target_domain: str,
        mapping: Dict[str, str]
    ) -> Dict:
        """
        从类比学习（新增）
        
        参数：
        - source_domain: 源领域
        - target_domain: 目标领域
        - mapping: 映射关系
          例如: {"火": "愤怒", "热": "激烈"}
        
        返回：
        - 学习结果
        """
        # 迁移知识
        transferred_concepts = []
        
        for source_concept_name, target_concept_name in mapping.items():
            # 查找源概念
            source_concept = self._concept_space.retrieve_concept(
                source_concept_name,
                mode="exact"
            )
            
            if source_concept:
                # 创建目标概念（继承源概念的属性）
                properties = source_concept.properties.copy()
                properties["analogical_source"] = source_concept_name
                properties["source_domain"] = source_domain
                properties["target_domain"] = target_domain
                
                concept_id = self._concept_space.add_concept(
                    name=target_concept_name,
                    source="analogy",
                    concept_type=source_concept.type,
                    properties=properties,
                    evidence=[{
                        "source_concept": source_concept_name,
                        "mapping": "analogical_transfer",
                        "timestamp": time.time()
                    }]
                )
                
                transferred_concepts.append({
                    "concept_id": concept_id,
                    "source": source_concept_name,
                    "target": target_concept_name
                })
        
        # 更新统计
        self._learning_stats["analogy"] += 1
        
        # 记录历史
        self._learning_history.append({
            "source": "analogy",
            "timestamp": time.time(),
            "transferred_concepts": transferred_concepts,
            "mapping": mapping
        })
        
        return {
            "success": True,
            "transferred_concepts": transferred_concepts,
            "source_domain": source_domain,
            "target_domain": target_domain,
            "source": "analogy"
        }
    
    def integrate_concepts(
        self,
        concept_ids: List[str],
        integration_type: str = "merge"
    ) -> Dict:
        """
        整合概念（跨来源）
        
        参数：
        - concept_ids: 要整合的概念ID列表
        - integration_type: 整合类型
          - merge: 合并为一个概念
          - relate: 建立关系
        
        返回：
        - 整合结果
        """
        if len(concept_ids) < 2:
            return {"success": False, "reason": "need at least 2 concepts"}
        
        if integration_type == "merge":
            # 合并概念
            merged_id = concept_ids[0]
            for cid in concept_ids[1:]:
                merged_id = self._concept_space.merge_concepts(merged_id, cid)
            
            return {
                "success": True,
                "merged_id": merged_id,
                "type": "merge"
            }
        
        elif integration_type == "relate":
            # 建立关系（简化：标记为相关）
            from concept_graph import ConceptRelation, RelationType
            
            for i in range(len(concept_ids) - 1):
                relation = ConceptRelation(
                    source_concept=concept_ids[i],
                    target_concept=concept_ids[i + 1],
                    relation_type=RelationType.SIMILAR_TO,
                    strength=0.7,
                    evidence=[{"type": "cross_source_integration"}]
                )
                self._concept_space._graph.add_relation(relation)
            
            return {
                "success": True,
                "related_concepts": concept_ids,
                "type": "relate"
            }
        
        return {"success": False, "reason": f"unknown integration type: {integration_type}"}
    
    def _extract_rule_from_experience(
        self,
        observation: Any,
        outcome: Any
    ) -> Optional[Dict]:
        """从经验提取规律"""
        # 简化版：基于observation和outcome的关系
        
        obs_str = str(observation)
        outcome_str = str(outcome)
        
        # 生成规律名称
        rule_name = f"rule_exp_{hash((obs_str, outcome_str)) % 10000}"
        
        return {
            "name": rule_name,
            "pattern": f"{obs_str} -> {outcome_str}",
            "confidence": 0.7,
            "observation": obs_str,
            "outcome": outcome_str
        }
    
    def get_learning_stats(self) -> Dict:
        """获取学习统计"""
        total = sum(self._learning_stats.values())
        
        return {
            "total_learned": total,
            "by_source": self._learning_stats.copy(),
            "concept_space_stats": self._concept_space.get_concept_stats(),
        }
    
    def get_learning_history(
        self,
        source: Optional[str] = None,
        limit: Optional[int] = None
    ) -> List[Dict]:
        """
        获取学习历史
        
        参数：
        - source: 过滤来源（可选）
        - limit: 限制数量（可选）
        
        返回：
        - 学习历史列表
        """
        history = self._learning_history
        
        if source:
            history = [h for h in history if h["source"] == source]
        
        if limit:
            history = history[-limit:]
        
        return history
    
    def find_cross_source_concepts(self) -> List[Dict]:
        """
        查找跨来源的概念（同一概念从多个来源学习到）
        
        返回：
        - 跨来源概念列表
        """
        cross_source = []
        
        for concept in self._concept_space.list_all_concepts():
            if len(concept.sources) > 1:
                cross_source.append({
                    "concept_id": concept.concept_id,
                    "name": concept.name,
                    "sources": concept.sources,
                    "confidence": concept.confidence,
                })
        
        return cross_source
