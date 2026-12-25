"""
统一概念空间（Unified Concept Space）

核心组件2：管理概念的添加、检索、推理

职责：
1. 接收来自多种来源的概念（经验、语言、推理）
2. 自动建立概念关系
3. 支持类比检索
4. 支持概念推理
"""

import uuid
from typing import Dict, List, Optional, Any, Callable
from concept_graph import (
    ConceptGraph,
    Concept,
    ConceptRelation,
    ConceptType,
    RelationType,
    AbstractionLevel
)


class UnifiedConceptSpace:
    """
    统一概念空间
    
    这是DN-Growth 通用智能的核心创新：
    - 所有概念（无论来源）都在同一空间中
    - 自动识别相似概念并合并
    - 支持跨模态的概念推理
    """
    
    def __init__(self):
        self._graph = ConceptGraph()
        
        # 来源处理器
        self._source_handlers: Dict[str, Callable] = {
            "experience": self._handle_experience_concept,
            "language": self._handle_language_concept,
            "reasoning": self._handle_reasoning_concept,
        }
        
        # 自动合并阈值
        self._merge_threshold = 0.85
    
    def add_concept(
        self,
        name: str,
        source: str,
        concept_type: ConceptType,
        properties: Optional[Dict[str, Any]] = None,
        evidence: Optional[List[Dict]] = None,
        grounding: Any = None,
        auto_merge: bool = True
    ) -> str:
        """
        添加概念（统一接口）
        
        参数：
        - name: 概念名称
        - source: 来源（experience/language/reasoning）
        - concept_type: 概念类型
        - properties: 属性
        - evidence: 证据
        - grounding: 接地信息（连接到内部表征）
        - auto_merge: 是否自动合并相似概念
        
        返回：
        - concept_id
        """
        # 检查是否已存在相同名称的概念
        existing = self._graph.find_by_name(name)
        
        if existing:
            # 更新已有概念
            return self._update_existing_concept(existing, source, evidence, grounding)
        
        # 创建新概念
        concept_id = str(uuid.uuid4())
        
        concept = Concept(
            concept_id=concept_id,
            name=name,
            type=concept_type,
            properties=properties or {},
            sources=[source],
            evidence=evidence or [],
            confidence=0.7,  # 初始置信度
            embeddings=None
        )
        
        # 添加接地信息
        if grounding:
            concept.properties["grounding"] = grounding
        
        # 调用来源特定的处理器
        if source in self._source_handlers:
            concept = self._source_handlers[source](concept)
        
        # 添加到图
        self._graph.add_concept(concept)
        
        # 自动推断关系
        self._infer_relations(concept)
        
        # 自动合并相似概念
        if auto_merge:
            similar = self._graph.find_similar(concept, threshold=self._merge_threshold)
            if similar:
                # 找到高度相似的概念，合并
                similar_concept, similarity = similar[0]
                return self.merge_concepts(concept_id, similar_concept.concept_id)
        
        return concept_id
    
    def _handle_experience_concept(self, concept: Concept) -> Concept:
        """
        处理来自经验的概念
        
        经验概念已经有内部表征（来自P1/DN）
        """
        concept.properties["grounded"] = True
        concept.properties["source_detail"] = "learned_from_experience"
        return concept
    
    def _handle_language_concept(self, concept: Concept) -> Concept:
        """
        处理来自语言的概念
        
        语言概念需要接地到内部表征
        """
        grounding = concept.properties.get("grounding")
        
        if grounding:
            # 已经提供了接地信息
            concept.properties["grounded"] = True
            concept.properties["source_detail"] = "grounded_from_language"
        else:
            # 尝试自动接地
            grounded = self._attempt_grounding(concept)
            if grounded:
                concept.properties["grounded"] = True
                concept.properties["grounding"] = grounded
                concept.properties["source_detail"] = "auto_grounded"
            else:
                concept.properties["grounded"] = False
                concept.properties["source_detail"] = "ungrounded_language"
                concept.confidence *= 0.7  # 降低未接地概念的置信度
        
        return concept
    
    def _handle_reasoning_concept(self, concept: Concept) -> Concept:
        """
        处理来自推理的概念
        
        推理产生的概念，基于已有概念
        """
        concept.properties["grounded"] = True  # 因为基于已接地的概念
        concept.properties["source_detail"] = "inferred_from_reasoning"
        return concept
    
    def _attempt_grounding(self, concept: Concept) -> Optional[Any]:
        """
        尝试自动接地
        
        策略：查找相似的已接地概念，复用其接地信息
        """
        similar = self._graph.find_similar(concept, threshold=0.8)
        
        for sim_concept, similarity in similar:
            if sim_concept.properties.get("grounded"):
                # 找到已接地的相似概念
                return {
                    "reference_concept": sim_concept.concept_id,
                    "similarity": similarity,
                    "grounding": sim_concept.properties.get("grounding")
                }
        
        return None
    
    def _update_existing_concept(
        self,
        existing: Concept,
        source: str,
        evidence: Optional[List[Dict]],
        grounding: Any
    ) -> str:
        """更新已有概念"""
        # 添加新来源
        if source not in existing.sources:
            existing.sources.append(source)
        
        # 添加新证据
        if evidence:
            existing.evidence.extend(evidence)
        
        # 更新接地信息
        if grounding and "grounding" not in existing.properties:
            existing.properties["grounding"] = grounding
            existing.properties["grounded"] = True
        
        # 提升置信度
        existing.confidence = min(existing.confidence + 0.1, 1.0)
        
        return existing.concept_id
    
    def _infer_relations(self, concept: Concept):
        """
        自动推断概念关系
        
        基于概念的属性和已有概念推断关系
        """
        # 1. 类别关系（IS_A）
        if "category" in concept.properties:
            category_name = concept.properties["category"]
            category_concept = self._graph.find_by_name(category_name)
            
            if category_concept:
                relation = ConceptRelation(
                    source_concept=concept.concept_id,
                    target_concept=category_concept.concept_id,
                    relation_type=RelationType.IS_A,
                    strength=0.9,
                    evidence=[{"type": "property", "key": "category"}]
                )
                self._graph.add_relation(relation)
        
        # 2. 因果关系（CAUSES）
        if "causes" in concept.properties:
            causes_list = concept.properties["causes"]
            if not isinstance(causes_list, list):
                causes_list = [causes_list]
            
            for effect_name in causes_list:
                # 先检查是否已存在，不存在则先创建
                effect_concept = self._graph.find_by_name(effect_name)
                
                if not effect_concept:
                    # 自动创建结果概念
                    effect_id = str(uuid.uuid4())
                    effect_concept = Concept(
                        concept_id=effect_id,
                        name=effect_name,
                        type=ConceptType.STATE,
                        properties={},
                        sources=["inferred"],
                        evidence=[],
                        confidence=0.6,
                        embeddings=None
                    )
                    self._graph.add_concept(effect_concept)
                
                if effect_concept:
                    relation = ConceptRelation(
                        source_concept=concept.concept_id,
                        target_concept=effect_concept.concept_id,
                        relation_type=RelationType.CAUSES,
                        strength=0.8,
                        evidence=[{"type": "property", "key": "causes"}]
                    )
                    self._graph.add_relation(relation)
        
        # 3. 相反关系（OPPOSITE_OF）
        if "opposite" in concept.properties:
            opposite_name = concept.properties["opposite"]
            opposite_concept = self._graph.find_by_name(opposite_name)
            
            if not opposite_concept:
                # 自动创建相反概念
                opposite_id = str(uuid.uuid4())
                opposite_concept = Concept(
                    concept_id=opposite_id,
                    name=opposite_name,
                    type=concept.type,
                    properties={},
                    sources=["inferred"],
                    evidence=[],
                    confidence=0.6,
                    embeddings=None
                )
                self._graph.add_concept(opposite_concept)
            
            if opposite_concept:
                relation = ConceptRelation(
                    source_concept=concept.concept_id,
                    target_concept=opposite_concept.concept_id,
                    relation_type=RelationType.OPPOSITE_OF,
                    strength=0.9,
                    evidence=[{"type": "property", "key": "opposite"}]
                )
                self._graph.add_relation(relation)
        
        # 4. 相似关系（SIMILAR_TO）
        similar_concepts = self._graph.find_similar(concept, threshold=0.6)
        
        # 只添加前3个最相似的（避免关系爆炸）
        for similar, similarity in similar_concepts[:3]:
            if similarity < self._merge_threshold:  # 不够相似到合并，但足够相似
                relation = ConceptRelation(
                    source_concept=concept.concept_id,
                    target_concept=similar.concept_id,
                    relation_type=RelationType.SIMILAR_TO,
                    strength=similarity,
                    evidence=[{"type": "computed", "similarity": similarity}]
                )
                self._graph.add_relation(relation)
    
    def retrieve_concept(
        self,
        query: str,
        mode: str = "exact"
    ) -> Optional[Concept]:
        """
        检索概念
        
        参数：
        - query: 查询（概念名称或描述）
        - mode: 检索模式
          - exact: 精确匹配
          - similar: 相似检索
          - analogical: 类比检索
        
        返回：
        - 概念（如果找到）
        """
        if mode == "exact":
            return self._graph.find_by_name(query)
        
        elif mode == "similar":
            # 创建临时概念用于相似度计算
            temp_concept = Concept(
                concept_id="temp",
                name=query,
                type=ConceptType.ENTITY,
                properties={},
                sources=[],
                evidence=[],
                confidence=1.0,
                embeddings=None
            )
            similar = self._graph.find_similar(temp_concept, threshold=0.5)
            return similar[0][0] if similar else None
        
        elif mode == "analogical":
            # 类比检索（基于关系结构）
            return self._analogical_retrieval(query)
        
        return None
    
    def _analogical_retrieval(self, query: str) -> Optional[Concept]:
        """
        类比检索
        
        策略：
        1. 先找到相似概念
        2. 然后找到具有相同关系结构的概念
        """
        # 第一步：找到相似概念
        temp_concept = Concept(
            concept_id="temp",
            name=query,
            type=ConceptType.ENTITY,
            properties={},
            sources=[],
            evidence=[],
            confidence=1.0,
            embeddings=None
        )
        similar = self._graph.find_similar(temp_concept, threshold=0.4)
        
        if not similar:
            return None
        
        # 第二步：找到关系结构相似的概念
        candidate_concept = similar[0][0]
        
        # 获取候选概念的关系模式
        relations = self._graph.get_relations(source=candidate_concept.concept_id)
        
        if relations:
            # 找到具有相同关系类型的其他概念
            for relation in relations:
                target = self._graph.get_concept(relation.target_concept)
                if target:
                    return target
        
        return candidate_concept
    
    def retrieve_multiple(
        self,
        query: str,
        mode: str = "similar",
        limit: int = 5
    ) -> List[tuple]:
        """
        检索多个概念
        
        返回：
        - [(概念, 相似度), ...] 列表
        """
        temp_concept = Concept(
            concept_id="temp",
            name=query,
            type=ConceptType.ENTITY,
            properties={},
            sources=[],
            evidence=[],
            confidence=1.0,
            embeddings=None
        )
        
        threshold = 0.5 if mode == "similar" else 0.3
        similar = self._graph.find_similar(temp_concept, threshold=threshold)
        
        return similar[:limit]
    
    def get_related_concepts(
        self,
        concept_id: str,
        relation_type: Optional[RelationType] = None
    ) -> List[Concept]:
        """
        获取相关概念
        
        参数：
        - concept_id: 概念ID
        - relation_type: 关系类型（可选）
        
        返回：
        - 相关概念列表
        """
        return self._graph.get_neighbors(concept_id, relation_type)
    
    def merge_concepts(
        self,
        concept_id1: str,
        concept_id2: str
    ) -> str:
        """
        合并概念
        
        当发现两个概念实际上是同一个时，合并它们
        
        返回：
        - 合并后的概念ID（保留concept_id1）
        """
        c1 = self._graph.get_concept(concept_id1)
        c2 = self._graph.get_concept(concept_id2)
        
        if not c1 or not c2:
            return concept_id1
        
        # 合并来源
        c1.sources = list(set(c1.sources + c2.sources))
        
        # 合并证据
        c1.evidence.extend(c2.evidence)
        
        # 合并属性（c1优先）
        for key, value in c2.properties.items():
            if key not in c1.properties:
                c1.properties[key] = value
        
        # 提升置信度
        c1.confidence = min((c1.confidence + c2.confidence) / 2 + 0.1, 1.0)
        
        # 如果c1未接地但c2已接地，使用c2的接地信息
        if not c1.properties.get("grounded") and c2.properties.get("grounded"):
            c1.properties["grounded"] = True
            if "grounding" in c2.properties:
                c1.properties["grounding"] = c2.properties["grounding"]
        
        # 转移c2的关系到c1
        relations_from_c2 = self._graph.get_relations(source=concept_id2)
        for relation in relations_from_c2:
            new_relation = ConceptRelation(
                source_concept=concept_id1,
                target_concept=relation.target_concept,
                relation_type=relation.relation_type,
                strength=relation.strength,
                evidence=relation.evidence
            )
            self._graph.add_relation(new_relation)
        
        relations_to_c2 = self._graph.get_relations(target=concept_id2)
        for relation in relations_to_c2:
            new_relation = ConceptRelation(
                source_concept=relation.source_concept,
                target_concept=concept_id1,
                relation_type=relation.relation_type,
                strength=relation.strength,
                evidence=relation.evidence
            )
            self._graph.add_relation(new_relation)
        
        # 移除c2
        self._graph.remove_concept(concept_id2)
        
        return concept_id1
    
    def get_concept_stats(self) -> Dict:
        """获取概念空间统计"""
        stats = self._graph.get_stats()
        stats["concepts_by_source"] = self._count_by_source()
        stats["grounded_concepts"] = self._count_grounded()
        return stats
    
    def _count_by_source(self) -> Dict[str, int]:
        """按来源统计概念数"""
        counts = {"experience": 0, "language": 0, "reasoning": 0}
        
        for concept in self._graph._concepts.values():
            for source in concept.sources:
                if source in counts:
                    counts[source] += 1
        
        return counts
    
    def _count_grounded(self) -> int:
        """统计已接地的概念数"""
        count = 0
        for concept in self._graph._concepts.values():
            if concept.properties.get("grounded"):
                count += 1
        return count
    
    def get_concept(self, concept_id: str) -> Optional[Concept]:
        """获取概念详情"""
        return self._graph.get_concept(concept_id)
    
    def list_all_concepts(self) -> List[Concept]:
        """列出所有概念"""
        return list(self._graph._concepts.values())
    
    def clear(self):
        """清空概念空间"""
        self._graph.clear()
    
    def abstract_concepts(
        self,
        concrete_concepts: List[str],
        target_level: AbstractionLevel
    ) -> List[Concept]:
        """
        从具体概念抽象出更高层次的概念
        
        例如：
        输入：["action_0_success", "action_1_success", "action_2_success"]
        抽象L2：["directional_action_pattern"]
        抽象L3：["exploration_strategy"]
        
        参数：
        - concrete_concepts: 具体概念名称列表或ID列表
        - target_level: 目标抽象层次
        
        返回：
        - 抽象概念列表
        """
        # 1. 找到共同模式
        common_patterns = self._find_common_patterns(concrete_concepts)
        
        # 2. 为每个模式创建抽象概念
        abstract_concepts = []
        for pattern in common_patterns:
            abstract_concept = self._create_abstract_concept(
                pattern,
                concrete_concepts,
                target_level
            )
            abstract_concepts.append(abstract_concept)
        
        # 3. 建立父子关系
        for concrete_name in concrete_concepts:
            for abstract_concept in abstract_concepts:
                self._link_parent_child(concrete_name, abstract_concept.concept_id)
        
        return abstract_concepts
    
    def _find_common_patterns(
        self,
        concept_names: List[str]
    ) -> List[Dict]:
        """
        找到概念之间的共同模式
        
        基于：
        - 属性相似性
        - 关系相似性
        - 行为相似性
        """
        patterns = []
        
        # 获取概念对象（支持名称或ID）
        concepts = []
        for name_or_id in concept_names:
            concept = self._graph.get_concept(name_or_id)
            if not concept:
                concept = self._graph.find_by_name(name_or_id)
            if concept:
                concepts.append(concept)
        
        if not concepts:
            return patterns
        
        # 模式1：共同属性
        common_props = self._find_common_properties(concepts)
        if common_props:
            patterns.append({
                "type": "common_properties",
                "properties": common_props,
            })
        
        # 模式2：共同关系
        common_rels = self._find_common_relations(concepts)
        if common_rels:
            patterns.append({
                "type": "common_relations",
                "relations": common_rels,
            })
        
        # 模式3：共同行为（同类型的概念）
        if all(c.type == concepts[0].type for c in concepts):
            patterns.append({
                "type": "common_behavior",
                "concept_type": concepts[0].type,
            })
        
        # 如果没有找到任何模式，创建一个默认模式
        if not patterns:
            patterns.append({
                "type": "common_behavior",
                "concept_type": concepts[0].type if concepts else ConceptType.ENTITY,
            })
        
        return patterns
    
    def _find_common_properties(self, concepts: List[Concept]) -> Dict:
        """找到共同属性"""
        if not concepts:
            return {}
        
        # 找到所有概念都有的属性
        common = {}
        first_props = concepts[0].properties
        
        for key, value in first_props.items():
            if all(c.properties.get(key) == value for c in concepts):
                common[key] = value
        
        return common
    
    def _find_common_relations(self, concepts: List[Concept]) -> List[str]:
        """找到共同关系类型"""
        if not concepts:
            return []
        
        # 获取第一个概念的关系类型
        first_relations = self._graph.get_relations(source=concepts[0].concept_id)
        first_rel_types = {r.relation_type.value for r in first_relations}
        
        # 找到所有概念都有的关系类型
        common_rel_types = first_rel_types.copy()
        for concept in concepts[1:]:
            relations = self._graph.get_relations(source=concept.concept_id)
            rel_types = {r.relation_type.value for r in relations}
            common_rel_types &= rel_types
        
        return list(common_rel_types)
    
    def _create_abstract_concept(
        self,
        pattern: Dict,
        source_concepts: List[str],
        level: AbstractionLevel
    ) -> Concept:
        """创建抽象概念"""
        # 生成抽象名称
        abstract_name = self._generate_abstract_name(pattern, level)
        
        # 计算通用性分数
        generality = self._compute_generality(pattern, source_concepts)
        
        # 确定概念类型：优先从源概念继承类型
        concept_type = ConceptType.RULE if level.value in ["pattern", "strategy"] else ConceptType.ENTITY
        
        # 获取源概念并确定类型
        source_concept_objs = []
        for name_or_id in source_concepts:
            concept = self._graph.get_concept(name_or_id)
            if not concept:
                concept = self._graph.find_by_name(name_or_id)
            if concept:
                source_concept_objs.append(concept)
        
        # 如果所有源概念类型相同，继承该类型
        if source_concept_objs and all(c.type == source_concept_objs[0].type for c in source_concept_objs):
            concept_type = source_concept_objs[0].type
        elif pattern.get("type") == "common_behavior" and "concept_type" in pattern:
            concept_type = pattern["concept_type"]
        
        # 获取源概念ID列表
        source_concept_ids = [c.concept_id for c in source_concept_objs]
        
        # 创建抽象概念
        concept_id = str(uuid.uuid4())
        abstract_concept = Concept(
            concept_id=concept_id,
            name=abstract_name,
            type=concept_type,
            properties=pattern.get("properties", {}).copy(),
            sources=["abstraction"],
            evidence=[],
            confidence=0.8,
            embeddings=None,
            abstraction_level=level,
            parent_concepts=[],
            child_concepts=source_concept_ids,
            generality_score=generality,
            abstraction_evidence=[{
                "source_concepts": source_concept_ids,
                "pattern": pattern,
                "level": level.value,
            }]
        )
        
        # 添加到概念空间
        self._graph.add_concept(abstract_concept)
        
        return abstract_concept
    
    def _link_parent_child(self, child_name_or_id: str, parent_id: str):
        """建立父子概念关系"""
        # 获取子概念
        child = self._graph.get_concept(child_name_or_id)
        if not child:
            child = self._graph.find_by_name(child_name_or_id)
        
        parent = self._graph.get_concept(parent_id)
        
        if child and parent:
            # 更新父子列表
            if parent_id not in child.parent_concepts:
                child.parent_concepts.append(parent_id)
            if child.concept_id not in parent.child_concepts:
                parent.child_concepts.append(child.concept_id)
            
            # 添加关系边
            relation = ConceptRelation(
                source_concept=child.concept_id,
                target_concept=parent_id,
                relation_type=RelationType.IS_A,
                strength=1.0,
                evidence=[{"type": "abstraction", "method": "parent_child_link"}]
            )
            self._graph.add_relation(relation)
    
    def _compute_generality(
        self,
        pattern: Dict,
        source_concepts: List[str]
    ) -> float:
        """
        计算通用性分数
        
        基于：
        - 覆盖的源概念数量
        - 模式的抽象程度
        - 跨环境出现频率
        """
        # 简化版：基于源概念数量
        base_score = min(len(source_concepts) / 10.0, 1.0)
        
        # 根据模式类型调整
        if pattern.get("type") == "common_behavior":
            base_score *= 1.2
        elif pattern.get("type") == "common_relations":
            base_score *= 1.15
        
        return min(base_score, 1.0)
    
    def _generate_abstract_name(
        self,
        pattern: Dict,
        level: AbstractionLevel
    ) -> str:
        """生成抽象概念名称"""
        prefix = level.value
        pattern_type = pattern.get("type", "unknown")
        
        # 基于模式类型生成名称
        if pattern_type == "common_properties":
            prop_keys = list(pattern.get("properties", {}).keys())
            if prop_keys:
                return f"{prefix}_{prop_keys[0]}_pattern"
            return f"{prefix}_shared_properties"
        elif pattern_type == "common_relations":
            rel_types = pattern.get("relations", [])
            if rel_types:
                return f"{prefix}_{rel_types[0]}_pattern"
            return f"{prefix}_shared_relations"
        elif pattern_type == "common_behavior":
            concept_type = pattern.get("concept_type")
            if concept_type:
                return f"{prefix}_{concept_type.value}_pattern"
            return f"{prefix}_behavior_pattern"
        else:
            return f"{prefix}_pattern_{abs(hash(str(pattern))) % 1000}"
    
    def get_concepts_by_level(
        self,
        level: AbstractionLevel
    ) -> List[Concept]:
        """获取指定层次的所有概念"""
        return [
            c for c in self._graph._concepts.values()
            if c.abstraction_level == level
        ]
    
    def get_transferable_concepts(
        self,
        min_generality: float = 0.6
    ) -> List[Concept]:
        """
        获取可迁移的概念
        
        可迁移概念的特征：
        - 通用性分数高
        - 抽象层次高（L3或L4）
        """
        transferable = []
        
        for concept in self._graph._concepts.values():
            if (concept.generality_score >= min_generality or
                concept.abstraction_level.value in ["strategy", "meta"]):
                transferable.append(concept)
        
        return transferable
