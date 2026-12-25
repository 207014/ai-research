"""
概念图（Concept Graph）

核心组件1：存储概念和关系的图结构
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Optional, Any
from enum import Enum


class ConceptType(Enum):
    """概念类型"""
    ENTITY = "entity"              # 实体（如"苹果"）
    PROPERTY = "property"          # 属性（如"红色"）
    RELATION = "relation"          # 关系（如"因果"）
    ACTION = "action"              # 动作（如"学习"）
    STATE = "state"                # 状态（如"能力不足"）
    RULE = "rule"                  # 规律（如"A→B"）


class AbstractionLevel(Enum):
    """抽象层次"""
    L0_RAW = "raw"              # 原始观察（如 [2,0,0,0]）
    L1_FEATURE = "feature"       # 特征层（如 "有空位"）
    L2_PATTERN = "pattern"       # 模式层（如 "相同数字相邻"）
    L3_STRATEGY = "strategy"     # 策略层（如 "合并相同数字"）
    L4_META = "meta"            # 元知识层（如 "探索-利用平衡"）


class RelationType(Enum):
    """关系类型"""
    IS_A = "is_a"                  # 类别关系
    PART_OF = "part_of"            # 部分关系
    CAUSES = "causes"              # 因果关系
    SIMILAR_TO = "similar_to"      # 相似关系
    OPPOSITE_OF = "opposite_of"    # 对立关系
    PREREQUISITE = "prerequisite"  # 前提关系


@dataclass
class Concept:
    """概念"""
    concept_id: str                          # 唯一ID
    name: str                                # 名称
    type: ConceptType                        # 类型
    properties: Dict[str, Any]               # 属性
    sources: List[str]                       # 来源（experience/language/reasoning）
    evidence: List[Dict]                     # 证据
    confidence: float                        # 置信度
    embeddings: Optional[Any] = None         # 表征向量（用于相似度计算）
    
    # 多层次抽象能力（新增字段，向后兼容）
    abstraction_level: AbstractionLevel = AbstractionLevel.L1_FEATURE
    parent_concepts: List[str] = field(default_factory=list)  # 更抽象的父概念ID列表
    child_concepts: List[str] = field(default_factory=list)   # 更具体的子概念ID列表
    generality_score: float = 0.5  # 通用性分数 (0=环境特定, 1=完全通用)
    abstraction_evidence: List[Dict] = field(default_factory=list)  # 抽象依据


@dataclass
class ConceptRelation:
    """概念关系"""
    source_concept: str            # 源概念ID
    target_concept: str            # 目标概念ID
    relation_type: RelationType    # 关系类型
    strength: float                # 关系强度
    evidence: List[Dict] = field(default_factory=list)  # 证据


class ConceptGraph:
    """
    概念图：存储概念和关系的图结构
    
    职责：
    - 存储概念节点
    - 存储概念关系边
    - 提供高效检索接口
    - 支持相似度计算
    """
    
    def __init__(self):
        self._concepts: Dict[str, Concept] = {}
        self._relations: List[ConceptRelation] = []
        
        # 索引（加速检索）
        self._name_to_id: Dict[str, str] = {}
        self._type_index: Dict[ConceptType, Set[str]] = {}
    
    def add_concept(self, concept: Concept) -> bool:
        """
        添加概念
        
        返回：
        - True: 成功添加
        - False: 概念ID已存在
        """
        if concept.concept_id in self._concepts:
            return False
        
        self._concepts[concept.concept_id] = concept
        self._name_to_id[concept.name] = concept.concept_id
        
        if concept.type not in self._type_index:
            self._type_index[concept.type] = set()
        self._type_index[concept.type].add(concept.concept_id)
        
        return True
    
    def get_concept(self, concept_id: str) -> Optional[Concept]:
        """获取概念"""
        return self._concepts.get(concept_id)
    
    def find_by_name(self, name: str) -> Optional[Concept]:
        """通过名称查找概念"""
        concept_id = self._name_to_id.get(name)
        return self._concepts.get(concept_id) if concept_id else None
    
    def find_by_type(self, concept_type: ConceptType) -> List[Concept]:
        """通过类型查找概念"""
        concept_ids = self._type_index.get(concept_type, set())
        return [self._concepts[cid] for cid in concept_ids]
    
    def add_relation(self, relation: ConceptRelation) -> bool:
        """
        添加关系
        
        返回：
        - True: 成功添加
        - False: 源或目标概念不存在
        """
        # 验证概念存在
        if (relation.source_concept not in self._concepts or
            relation.target_concept not in self._concepts):
            return False
        
        self._relations.append(relation)
        return True
    
    def get_relations(
        self,
        source: Optional[str] = None,
        target: Optional[str] = None,
        relation_type: Optional[RelationType] = None
    ) -> List[ConceptRelation]:
        """
        获取关系
        
        参数：
        - source: 源概念ID（可选）
        - target: 目标概念ID（可选）
        - relation_type: 关系类型（可选）
        
        返回：
        - 符合条件的关系列表
        """
        relations = self._relations
        
        if source:
            relations = [r for r in relations if r.source_concept == source]
        if target:
            relations = [r for r in relations if r.target_concept == target]
        if relation_type:
            relations = [r for r in relations if r.relation_type == relation_type]
        
        return relations
    
    def get_neighbors(self, concept_id: str, relation_type: Optional[RelationType] = None) -> List[Concept]:
        """
        获取邻居概念
        
        参数：
        - concept_id: 概念ID
        - relation_type: 关系类型（可选，不指定则返回所有类型的邻居）
        
        返回：
        - 邻居概念列表
        """
        neighbors = set()
        
        # 出边
        for relation in self.get_relations(source=concept_id, relation_type=relation_type):
            neighbors.add(relation.target_concept)
        
        # 入边
        for relation in self.get_relations(target=concept_id, relation_type=relation_type):
            neighbors.add(relation.source_concept)
        
        return [self._concepts[cid] for cid in neighbors if cid in self._concepts]
    
    def find_similar(self, concept: Concept, threshold: float = 0.7) -> List[tuple]:
        """
        查找相似概念
        
        参数：
        - concept: 查询概念
        - threshold: 相似度阈值
        
        返回：
        - [(概念, 相似度), ...] 按相似度降序排列
        """
        similar = []
        
        for existing_id, existing in self._concepts.items():
            if existing_id == concept.concept_id:
                continue
            
            # 计算相似度
            similarity = self._compute_similarity(concept, existing)
            
            if similarity >= threshold:
                similar.append((existing, similarity))
        
        # 按相似度排序
        similar.sort(key=lambda x: x[1], reverse=True)
        return similar
    
    def _compute_similarity(self, c1: Concept, c2: Concept) -> float:
        """
        计算概念相似度
        
        策略：
        1. 类型相同 +0.3
        2. 名称相似 +0.4
        3. 属性重叠 +0.3
        """
        score = 0.0
        
        # 1. 类型相同
        if c1.type == c2.type:
            score += 0.3
        
        # 2. 名称相似
        name1_lower = c1.name.lower()
        name2_lower = c2.name.lower()
        
        if name1_lower == name2_lower:
            score += 0.4
        elif name1_lower in name2_lower or name2_lower in name1_lower:
            score += 0.3
        elif self._has_common_words(name1_lower, name2_lower):
            score += 0.2
        
        # 3. 属性重叠
        if c1.properties and c2.properties:
            common_keys = set(c1.properties.keys()) & set(c2.properties.keys())
            if common_keys:
                overlap_ratio = len(common_keys) / max(len(c1.properties), len(c2.properties))
                score += 0.3 * overlap_ratio
        
        return min(score, 1.0)
    
    def _has_common_words(self, name1: str, name2: str) -> bool:
        """检查两个名称是否有共同词"""
        words1 = set(name1.split())
        words2 = set(name2.split())
        return len(words1 & words2) > 0
    
    def remove_concept(self, concept_id: str) -> bool:
        """
        移除概念（及其相关关系）
        
        返回：
        - True: 成功移除
        - False: 概念不存在
        """
        if concept_id not in self._concepts:
            return False
        
        concept = self._concepts[concept_id]
        
        # 从索引中移除
        if concept.name in self._name_to_id:
            del self._name_to_id[concept.name]
        
        if concept.type in self._type_index:
            self._type_index[concept.type].discard(concept_id)
        
        # 移除相关关系
        self._relations = [
            r for r in self._relations
            if r.source_concept != concept_id and r.target_concept != concept_id
        ]
        
        # 移除概念
        del self._concepts[concept_id]
        
        return True
    
    def get_stats(self) -> Dict:
        """获取图统计信息"""
        return {
            "total_concepts": len(self._concepts),
            "total_relations": len(self._relations),
            "concepts_by_type": {
                ctype.value: len(self._type_index.get(ctype, set()))
                for ctype in ConceptType
            },
        }
    
    def clear(self):
        """清空图"""
        self._concepts.clear()
        self._relations.clear()
        self._name_to_id.clear()
        self._type_index.clear()
