"""
语言接地（Language Grounding）

将自然语言连接到内部概念空间

职责：
1. 解析自然语言语句
2. 提取概念和关系
3. 将语言接地到统一概念空间
4. 生成可执行的内部表示
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from unified_concept_space import UnifiedConceptSpace, ConceptType
import re


@dataclass
class ParsedStatement:
    """解析后的语句"""
    statement_type: str           # "fact" | "rule" | "question" | "command"
    subject: Optional[str]
    predicate: Optional[str]
    object: Optional[str]
    concepts: List[str]           # 涉及的概念
    relations: List[Dict]         # 关系
    confidence: float


class LanguageGrounding:
    """
    语言接地：将语言连接到内部概念
    
    核心职责：
    1. 解析自然语言
    2. 提取概念
    3. 连接到统一概念空间
    4. 生成可执行的内部表示
    """
    
    def __init__(self, concept_space: UnifiedConceptSpace):
        self._concept_space = concept_space
        
        # 简单的词汇映射（核心词汇）
        self._vocabulary = {
            # 能力相关
            "能力": "capability",
            "技能": "capability",
            "水平": "capability",
            
            # 状态相关
            "不足": "insufficient",
            "低下": "insufficient",
            "缺乏": "lack",
            "很": "very",
            "热": "hot",
            "冷": "cold",
            
            # 动作相关
            "学习": "learn",
            "提升": "improve",
            "练习": "practice",
            
            # 关系相关
            "导致": "causes",
            "因为": "because",
            "如果": "if",
            "那么": "then",
            
            # 实体相关
            "火": "fire",
            "水": "water",
            "冰": "ice",
        }
    
    def parse(self, utterance: str) -> ParsedStatement:
        """
        解析语句
        
        参数：
        - utterance: 自然语言语句
        
        返回：
        - ParsedStatement
        """
        utterance = utterance.strip()
        
        # 1. 判断语句类型
        statement_type = self._classify_statement(utterance)
        
        # 2. 提取概念
        concepts = self._extract_concepts(utterance)
        
        # 3. 提取关系
        relations = self._extract_relations(utterance, concepts)
        
        # 4. 解析主谓宾（简化版）
        subject, predicate, obj = self._parse_spo(utterance)
        
        return ParsedStatement(
            statement_type=statement_type,
            subject=subject,
            predicate=predicate,
            object=obj,
            concepts=concepts,
            relations=relations,
            confidence=0.7
        )
    
    def _classify_statement(self, utterance: str) -> str:
        """分类语句类型"""
        if "？" in utterance or "?" in utterance:
            return "question"
        elif "学习" in utterance or "做" in utterance:
            return "command"
        elif "导致" in utterance or "因为" in utterance or "如果" in utterance:
            return "rule"
        else:
            return "fact"
    
    def _extract_concepts(self, utterance: str) -> List[str]:
        """提取概念"""
        concepts = []
        
        # 简化版：提取词汇中的已知概念
        for word, concept in self._vocabulary.items():
            if word in utterance:
                concepts.append(concept)
        
        # 提取可能的新概念（名词短语）
        # 简化版：提取连续的汉字
        pattern = r'[\u4e00-\u9fa5]{2,}'
        matches = re.findall(pattern, utterance)
        
        for match in matches:
            if match not in self._vocabulary and len(match) <= 4:
                concepts.append(match)
        
        return list(set(concepts))
    
    def _extract_relations(
        self,
        utterance: str,
        concepts: List[str]
    ) -> List[Dict]:
        """提取关系"""
        relations = []
        
        # 因果关系
        if "导致" in utterance:
            # 简化：A导致B
            parts = utterance.split("导致")
            if len(parts) == 2:
                relations.append({
                    "type": "causes",
                    "source": parts[0].strip(),
                    "target": parts[1].strip()
                })
        
        # 条件关系
        if "如果" in utterance and "那么" in utterance:
            parts = utterance.split("那么")
            if len(parts) == 2:
                condition = parts[0].replace("如果", "").strip()
                consequence = parts[1].strip()
                relations.append({
                    "type": "if_then",
                    "condition": condition,
                    "consequence": consequence
                })
        
        # 属性关系（主语+形容词）
        if "很" in utterance:
            # 简化：X很Y -> X具有属性Y
            for word, concept in self._vocabulary.items():
                if word in utterance and concept in ["hot", "cold"]:
                    # 找到主语
                    before = utterance.split("很")[0]
                    subject_match = re.findall(r'[\u4e00-\u9fa5]+', before)
                    if subject_match:
                        subject = subject_match[-1]
                        relations.append({
                            "type": "has_property",
                            "subject": subject,
                            "property": concept
                        })
        
        return relations
    
    def _parse_spo(self, utterance: str) -> tuple:
        """解析主谓宾（Subject-Predicate-Object）"""
        # 极简版：基于关键词
        
        subject = None
        predicate = None
        obj = None
        
        # 寻找主语（通常在句首）
        words = utterance.split()
        if words:
            # 提取第一个汉字词
            match = re.match(r'[\u4e00-\u9fa5]+', utterance)
            if match:
                subject = match.group()
        
        # 寻找谓语（动词）
        for word, concept in self._vocabulary.items():
            if word in utterance and concept in ["learn", "improve", "practice"]:
                predicate = concept
                break
        
        # 寻找宾语（简化）
        if "很" in utterance:
            # X很Y -> predicate=很, object=Y
            predicate = "is"
            parts = utterance.split("很")
            if len(parts) == 2:
                obj = parts[1].strip()
        
        return subject, predicate, obj
    
    def ground_to_concepts(
        self,
        parsed: ParsedStatement
    ) -> List[str]:
        """
        接地到概念空间
        
        参数：
        - parsed: 解析后的语句
        
        返回：
        - 概念ID列表
        """
        concept_ids = []
        
        # 添加提取的概念到概念空间
        for concept_name in parsed.concepts:
            # 检查是否已存在
            existing = self._concept_space.retrieve_concept(
                concept_name,
                mode="exact"
            )
            
            if existing:
                concept_ids.append(existing.concept_id)
            else:
                # 添加新概念
                concept_id = self._concept_space.add_concept(
                    name=concept_name,
                    source="language",
                    concept_type=ConceptType.ENTITY,  # 默认类型
                    properties={},
                    evidence=[{"utterance": str(parsed.statement_type)}]
                )
                concept_ids.append(concept_id)
        
        # 添加关系
        for relation in parsed.relations:
            # 简化：记录在概念属性中
            pass
        
        return concept_ids
    
    def extract_rule(self, parsed: ParsedStatement) -> Optional[Dict]:
        """
        从解析的语句中提取规律
        
        参数：
        - parsed: 解析后的语句
        
        返回：
        - 规律字典（如果是规律语句）
        """
        if parsed.statement_type != "rule":
            return None
        
        # 从关系中提取规律
        for relation in parsed.relations:
            if relation["type"] == "causes":
                return {
                    "name": f"rule_{hash(str(relation)) % 10000}",
                    "pattern": f"{relation['source']} -> {relation['target']}",
                    "confidence": parsed.confidence,
                    "source": relation["source"],
                    "target": relation["target"]
                }
            elif relation["type"] == "if_then":
                return {
                    "name": f"rule_{hash(str(relation)) % 10000}",
                    "pattern": f"if {relation['condition']} then {relation['consequence']}",
                    "confidence": parsed.confidence,
                    "condition": relation["condition"],
                    "consequence": relation["consequence"]
                }
        
        return None
