"""
概念适配器（Concept Adapter）

Phase E8: 概念适配能力

核心突破：
- 解决离散↔连续的概念转换问题
- 解决数值↔符号的概念转换问题
- 让系统能够"翻译"概念，使其适配目标环境

不是简单的数值映射，而是"语义保留的跨模态翻译"：
- 保留概念的"意图"
- 改变"表达方式"
- 适应目标环境的特性

解决Phase E7发现的问题：
- Memory（离散）→ CartPole（连续）：-18%性能下降
- 原因：离散概念直接迁移到连续环境，不做调整
"""

import time
import uuid
from typing import Dict, List, Optional, Tuple, Any
from copy import deepcopy
from concept_graph import AbstractionLevel


class ConceptAdapter:
    """
    概念适配器
    
    职责：
    1. 判断概念是否需要适配
    2. 执行4种核心转换：
       - 离散 → 连续
       - 连续 → 离散
       - 数值 → 符号
       - 符号 → 数值
    3. 调整抽象层次
    4. 保留概念关系
    5. 提供可逆适配
    """
    
    def __init__(self):
        # 标准映射规则
        self._symbolic_to_numeric = {
            "very_high": 0.95,
            "high": 0.8,
            "moderate": 0.5,
            "low": 0.2,
            "very_low": 0.05,
            "critical": 1.0,
            "important": 0.7,
            "normal": 0.4,
            "minor": 0.1,
        }
        
        self._numeric_to_symbolic_ranges = [
            (0.9, 1.0, "very_high"),
            (0.7, 0.9, "high"),
            (0.4, 0.7, "moderate"),
            (0.15, 0.4, "low"),
            (0.0, 0.15, "very_low"),
        ]
        
        # 离散到连续的标准缩放因子
        self._discrete_to_continuous_scale = 0.1
        
        # 连续到离散的分级数
        self._continuous_to_discrete_levels = 6  # 0-5
        
        # 适配历史（用于可逆性）
        self._adaptation_history: Dict[str, Dict] = {}
    
    def needs_adaptation(
        self,
        concept: Dict,
        source_env_features: Dict,
        target_env_features: Dict
    ) -> Tuple[bool, str]:
        """
        判断是否需要适配
        
        参数：
        - concept: 概念（Dict格式）
        - source_env_features: 源环境特征
        - target_env_features: 目标环境特征
        
        返回：
        - needs: bool - 是否需要适配
        - reason: str - 原因
        """
        reasons = []
        
        # 检查1：状态空间类型不匹配
        source_state_type = source_env_features.get("state_space_type", "unknown")
        target_state_type = target_env_features.get("state_space_type", "unknown")
        
        if source_state_type != target_state_type:
            if source_state_type == "discrete" and target_state_type == "continuous":
                reasons.append("discrete_to_continuous_required")
            elif source_state_type == "continuous" and target_state_type == "discrete":
                reasons.append("continuous_to_discrete_required")
        
        # 检查2：概念包含离散值但目标环境需要连续控制
        if target_env_features.get("requires_precise_control", False):
            if "discrete_change" in concept.get("attributes", {}):
                reasons.append("discrete_action_in_continuous_control")
            if "discrete_level" in concept.get("attributes", {}):
                reasons.append("discrete_level_in_continuous_control")
        
        # 检查3：概念包含连续值但目标环境只支持离散动作
        if source_env_features.get("requires_precise_control", False) and \
           target_env_features.get("action_space_type") == "discrete":
            if "continuous_change" in concept.get("attributes", {}):
                reasons.append("continuous_action_in_discrete_space")
            if "adjustment_magnitude" in concept.get("attributes", {}):
                reasons.append("continuous_magnitude_in_discrete_space")
        
        # 检查4：符号概念在数值环境
        if target_env_features.get("requires_numeric_values", False):
            attrs = concept.get("attributes", {})
            for key, value in attrs.items():
                if isinstance(value, str) and value in self._symbolic_to_numeric:
                    reasons.append(f"symbolic_{key}_in_numeric_environment")
                    break
        
        # 检查5：数值概念在符号推理环境
        if target_env_features.get("reasoning_mode") == "symbolic":
            attrs = concept.get("attributes", {})
            for key, value in attrs.items():
                if isinstance(value, (int, float)) and 0 <= value <= 1:
                    reasons.append(f"numeric_{key}_in_symbolic_reasoning")
                    break
        
        needs = len(reasons) > 0
        reason = "; ".join(reasons) if reasons else "no_adaptation_needed"
        
        return needs, reason
    
    def adapt_concept(
        self,
        concept: Dict,
        target_env_features: Dict
    ) -> Dict:
        """
        适配概念到目标环境
        
        参数：
        - concept: 来自UnifiedConceptSpace的概念（Dict格式）
        - target_env_features: 目标环境特征
        
        返回：
        - 适配后的概念（新的Dict，不修改原概念）
        """
        # 深拷贝，不修改原概念
        adapted = deepcopy(concept)
        
        # 确保有attributes字段
        if "attributes" not in adapted:
            adapted["attributes"] = {}
        
        # 记录适配前的状态
        original_state = deepcopy(concept)
        
        # 判断需要哪种类型的适配
        adaptations_applied = []
        
        # 1. 离散→连续转换
        if self._has_discrete_values(adapted):
            if target_env_features.get("state_space_type") == "continuous" or \
               target_env_features.get("requires_precise_control", False):
                adapted = self._adapt_discrete_to_continuous(adapted)
                adaptations_applied.append("discrete_to_continuous")
        
        # 2. 连续→离散转换
        if self._has_continuous_values(adapted):
            if target_env_features.get("state_space_type") == "discrete" or \
               target_env_features.get("action_space_type") == "discrete":
                adapted = self._adapt_continuous_to_discrete(adapted)
                adaptations_applied.append("continuous_to_discrete")
        
        # 3. 数值→符号转换
        if self._has_numeric_values(adapted):
            if target_env_features.get("reasoning_mode") == "symbolic":
                adapted = self._adapt_numeric_to_symbolic(adapted)
                adaptations_applied.append("numeric_to_symbolic")
        
        # 4. 符号→数值转换
        if self._has_symbolic_values(adapted):
            if target_env_features.get("requires_numeric_values", False):
                adapted = self._adapt_symbolic_to_numeric(adapted)
                adaptations_applied.append("symbolic_to_numeric")
        
        # 添加适配元信息
        if adaptations_applied:
            adapted["adaptation_metadata"] = {
                "is_adapted": True,
                "adaptation_types": adaptations_applied,
                "adaptation_timestamp": time.time(),
                "source_env_type": target_env_features.get("source_type", "unknown"),
                "target_env_type": target_env_features.get("environment_type", "unknown"),
                "can_reverse": True,
                "confidence": self._compute_adaptation_confidence(adaptations_applied),
                "original_concept_id": concept.get("concept_id", str(uuid.uuid4()))
            }
            
            # 保存到历史（用于可逆）
            adaptation_id = adapted["adaptation_metadata"]["original_concept_id"]
            self._adaptation_history[adaptation_id] = {
                "original": original_state,
                "adapted": adapted,
                "timestamp": time.time()
            }
        else:
            adapted["adaptation_metadata"] = {
                "is_adapted": False,
                "adaptation_types": [],
                "adaptation_timestamp": time.time(),
                "source_env_type": target_env_features.get("source_type", "unknown"),
                "target_env_type": target_env_features.get("environment_type", "unknown"),
                "can_reverse": False,
                "confidence": 1.0,
                "original_concept_id": concept.get("concept_id", str(uuid.uuid4()))
            }
        
        return adapted
    
    def _has_discrete_values(self, concept: Dict) -> bool:
        """检查概念是否包含离散值"""
        attrs = concept.get("attributes", {})
        discrete_keys = ["discrete_change", "discrete_level", "discrete_value", "step_size"]
        return any(key in attrs for key in discrete_keys)
    
    def _has_continuous_values(self, concept: Dict) -> bool:
        """检查概念是否包含连续值"""
        attrs = concept.get("attributes", {})
        continuous_keys = ["continuous_change", "adjustment_magnitude", "response_sensitivity", "continuous_value"]
        return any(key in attrs for key in continuous_keys)
    
    def _has_numeric_values(self, concept: Dict) -> bool:
        """检查概念是否包含数值（0-1范围）"""
        attrs = concept.get("attributes", {})
        for key, value in attrs.items():
            if isinstance(value, (int, float)) and 0 <= value <= 1:
                if key not in ["confidence", "strength"]:  # 排除元数据字段
                    return True
        return False
    
    def _has_symbolic_values(self, concept: Dict) -> bool:
        """检查概念是否包含符号值"""
        attrs = concept.get("attributes", {})
        for value in attrs.values():
            if isinstance(value, str) and value in self._symbolic_to_numeric:
                return True
        return False
    
    def _adapt_discrete_to_continuous(self, concept: Dict) -> Dict:
        """离散→连续转换"""
        attrs = concept["attributes"]
        
        # 转换discrete_change
        if "discrete_change" in attrs:
            discrete_val = attrs["discrete_change"]
            continuous_val = discrete_val * self._discrete_to_continuous_scale
            attrs["continuous_change"] = continuous_val
            attrs["original_discrete_value"] = discrete_val
            
            # 保留方向信息
            if "direction" not in attrs:
                attrs["direction"] = "increase" if discrete_val > 0 else "decrease"
        
        # 转换discrete_level
        if "discrete_level" in attrs:
            discrete_level = attrs["discrete_level"]
            # 将离散级别(0-5)转换为连续值(0-1)
            continuous_val = discrete_level / self._continuous_to_discrete_levels
            attrs["continuous_level"] = continuous_val
            attrs["original_discrete_level"] = discrete_level
        
        # 转换step_size
        if "step_size" in attrs:
            step_size = attrs["step_size"]
            attrs["continuous_step"] = step_size * self._discrete_to_continuous_scale
            attrs["original_step_size"] = step_size
        
        # 更新概念名称
        if "name" in concept:
            concept["name"] = concept["name"] + "_continuous"
        
        # 标注适配来源
        attrs["adaptation_source"] = "discrete_to_continuous"
        
        return concept
    
    def _adapt_continuous_to_discrete(self, concept: Dict) -> Dict:
        """连续→离散转换"""
        attrs = concept["attributes"]
        
        # 转换continuous_change
        if "continuous_change" in attrs:
            continuous_val = attrs["continuous_change"]
            discrete_val = int(round(continuous_val / self._discrete_to_continuous_scale))
            attrs["discrete_change"] = discrete_val
            attrs["original_continuous_value"] = continuous_val
        
        # 转换adjustment_magnitude
        if "adjustment_magnitude" in attrs:
            magnitude = attrs["adjustment_magnitude"]
            # 量化为离散级别(0-5)
            discrete_level = self._quantize_to_discrete(magnitude)
            attrs["discrete_level"] = discrete_level
            attrs["original_adjustment_magnitude"] = magnitude
        
        # 转换response_sensitivity
        if "response_sensitivity" in attrs:
            sensitivity = attrs["response_sensitivity"]
            # 转换为类别
            category = self._numeric_to_category(sensitivity)
            attrs["sensitivity_category"] = category
            attrs["original_response_sensitivity"] = sensitivity
        
        # 更新概念名称
        if "name" in concept:
            concept["name"] = concept["name"] + "_discrete"
        
        # 标注适配来源
        attrs["adaptation_source"] = "continuous_to_discrete"
        
        return concept
    
    def _adapt_numeric_to_symbolic(self, concept: Dict) -> Dict:
        """数值→符号转换"""
        attrs = concept["attributes"]
        
        # 转换所有数值属性为符号
        for key, value in list(attrs.items()):
            if isinstance(value, (int, float)) and 0 <= value <= 1:
                if key not in ["confidence", "strength"]:
                    symbolic_val = self._numeric_to_symbol(value)
                    attrs[f"{key}_symbolic"] = symbolic_val
                    attrs[f"original_{key}_numeric"] = value
        
        # 添加符号映射规则
        attrs["symbolic_mapping"] = {
            "very_high": ">0.9",
            "high": "0.7-0.9",
            "moderate": "0.4-0.7",
            "low": "0.15-0.4",
            "very_low": "<0.15"
        }
        
        # 更新概念名称
        if "name" in concept:
            concept["name"] = concept["name"] + "_symbolic"
        
        # 标注适配来源
        attrs["adaptation_source"] = "numeric_to_symbolic"
        
        return concept
    
    def _adapt_symbolic_to_numeric(self, concept: Dict) -> Dict:
        """符号→数值转换"""
        attrs = concept["attributes"]
        
        # 保存原始符号值
        original_symbols = {}
        
        # 转换所有符号属性为数值
        for key, value in list(attrs.items()):
            if isinstance(value, str) and value in self._symbolic_to_numeric:
                numeric_val = self._symbolic_to_numeric[value]
                attrs[f"{key}_score"] = numeric_val
                original_symbols[key] = value
        
        # 保存原始符号
        if original_symbols:
            attrs["original_symbols"] = original_symbols
        
        # 更新概念名称
        if "name" in concept:
            concept["name"] = concept["name"] + "_numeric"
        
        # 标注适配来源
        attrs["adaptation_source"] = "symbolic_to_numeric"
        
        return concept
    
    def _quantize_to_discrete(self, value: float) -> int:
        """将连续值量化为离散级别(0-5)"""
        if value <= 0.0:
            return 0
        elif value >= 1.0:
            return 5
        else:
            return int(round(value * self._continuous_to_discrete_levels))
    
    def _numeric_to_symbol(self, value: float) -> str:
        """将数值转换为符号"""
        for min_val, max_val, symbol in self._numeric_to_symbolic_ranges:
            if min_val <= value <= max_val:
                return symbol
        return "moderate"  # 默认值
    
    def _numeric_to_category(self, value: float) -> str:
        """将数值转换为类别（简化版）"""
        if value > 0.7:
            return "high"
        elif value > 0.4:
            return "moderate"
        else:
            return "low"
    
    def _compute_adaptation_confidence(self, adaptations: List[str]) -> float:
        """计算适配置信度"""
        # 基础置信度
        base_confidence = 0.8
        
        # 每种适配类型有不同的置信度
        confidence_map = {
            "discrete_to_continuous": 0.85,
            "continuous_to_discrete": 0.75,  # 略低，因为有信息损失
            "numeric_to_symbolic": 0.8,
            "symbolic_to_numeric": 0.9,  # 较高，因为映射明确
        }
        
        if not adaptations:
            return 1.0
        
        # 取所有适配类型的平均置信度
        confidences = [confidence_map.get(adapt, base_confidence) for adapt in adaptations]
        return sum(confidences) / len(confidences)
    
    def adjust_abstraction_level(
        self,
        concept: Dict,
        target_level: int
    ) -> Dict:
        """
        调整概念的抽象层次
        
        参数：
        - concept: 概念
        - target_level: 目标层次(1-4)
        
        返回：
        - 调整后的概念
        """
        adapted = deepcopy(concept)
        
        current_level = self._get_abstraction_level_value(
            concept.get("abstraction_level", "feature")
        )
        
        if current_level == target_level:
            return adapted
        
        if current_level < target_level:
            # 提升抽象层次（泛化）
            adapted = self._generalize_concept(adapted, target_level - current_level)
        else:
            # 降低抽象层次（具体化）
            adapted = self._concretize_concept(adapted, current_level - target_level)
        
        # 更新抽象层次
        adapted["abstraction_level"] = self._get_abstraction_level_name(target_level)
        
        return adapted
    
    def _get_abstraction_level_value(self, level_name: str) -> int:
        """将抽象层次名称转换为数值"""
        level_map = {
            "raw": 0,
            "feature": 1,
            "pattern": 2,
            "strategy": 3,
            "meta": 4
        }
        return level_map.get(level_name, 1)
    
    def _get_abstraction_level_name(self, level_value: int) -> str:
        """将抽象层次数值转换为名称"""
        name_map = {
            0: "raw",
            1: "feature",
            2: "pattern",
            3: "strategy",
            4: "meta"
        }
        return name_map.get(level_value, "feature")
    
    def _generalize_concept(self, concept: Dict, levels: int) -> Dict:
        """泛化概念（提升抽象层次）"""
        attrs = concept["attributes"]
        
        # L1→L2: 泛化具体值
        if levels >= 1:
            # 移除具体数值，保留模式
            if "position" in attrs:
                attrs["condition"] = "value < threshold"
                attrs.pop("position", None)
            if "specific_action" in attrs:
                attrs["action_pattern"] = attrs.pop("specific_action")
        
        # L2→L3: 提取策略
        if levels >= 2:
            # 将模式提升为策略
            if "condition" in attrs:
                attrs["strategy"] = f"apply_when({attrs['condition']})"
        
        # L3→L4: 提取元知识
        if levels >= 3:
            # 将策略提升为元知识
            if "strategy" in attrs:
                attrs["meta_principle"] = "conditional_adaptation"
        
        # 更新名称
        if "name" in concept:
            concept["name"] = concept["name"].replace("_at_", "_pattern_")
        
        return concept
    
    def _concretize_concept(self, concept: Dict, levels: int) -> Dict:
        """具体化概念（降低抽象层次）"""
        attrs = concept["attributes"]
        
        # L4→L3: 具体化元知识
        if levels >= 1:
            if "meta_principle" in attrs:
                attrs["strategy"] = "apply_conditional_logic"
                attrs.pop("meta_principle", None)
        
        # L3→L2: 具体化策略
        if levels >= 1:  # 修复：从L3降低1级就到L2
            if "strategy" in attrs:
                attrs["condition"] = "specific_threshold_check"
                # 只有降低超过1级才移除strategy
                if levels >= 2:
                    attrs.pop("strategy", None)
        
        # L2→L1: 具体化模式
        if levels >= 2:  # 修复：从L3降低2级才到L1
            if "condition" in attrs:
                attrs["position"] = 0  # 默认具体位置
                attrs["specific_action"] = "default_action"
                # 只有降低超过2级才移除condition
                if levels >= 3:
                    attrs.pop("condition", None)
        
        return concept
    
    def adapt_with_relations(
        self,
        concepts: List[Dict],
        target_env_features: Dict
    ) -> List[Dict]:
        """
        适配多个概念，保留它们之间的关系
        
        参数：
        - concepts: 有关联的多个概念
        - target_env_features: 目标环境特征
        
        返回：
        - 适配后的概念列表，关系保持一致
        """
        # 记录原始关系
        relations = self._extract_relations(concepts)
        
        # 适配每个概念
        adapted_concepts = []
        concept_id_map = {}  # 原ID -> 适配后的概念
        
        for concept in concepts:
            adapted = self.adapt_concept(concept, target_env_features)
            adapted_concepts.append(adapted)
            
            original_id = concept.get("concept_id", concept.get("name"))
            concept_id_map[original_id] = adapted
        
        # 重建关系
        self._rebuild_relations(adapted_concepts, relations, concept_id_map)
        
        return adapted_concepts
    
    def _extract_relations(self, concepts: List[Dict]) -> List[Dict]:
        """提取概念之间的关系"""
        relations = []
        
        for concept in concepts:
            # 检查attributes中的关系线索
            attrs = concept.get("attributes", {})
            
            if "causes" in attrs:
                relations.append({
                    "type": "causes",
                    "source": concept.get("concept_id", concept.get("name")),
                    "target": attrs["causes"]
                })
            
            if "requires" in attrs:
                relations.append({
                    "type": "requires",
                    "source": concept.get("concept_id", concept.get("name")),
                    "target": attrs["requires"]
                })
            
            if "similar_to" in attrs:
                relations.append({
                    "type": "similar_to",
                    "source": concept.get("concept_id", concept.get("name")),
                    "target": attrs["similar_to"]
                })
        
        return relations
    
    def _rebuild_relations(
        self,
        adapted_concepts: List[Dict],
        relations: List[Dict],
        concept_id_map: Dict
    ):
        """重建关系"""
        for relation in relations:
            source_id = relation["source"]
            target_id = relation["target"]
            rel_type = relation["type"]
            
            # 查找适配后的源概念
            if source_id in concept_id_map:
                source_concept = concept_id_map[source_id]
                
                # 更新关系指向适配后的目标
                if target_id in concept_id_map:
                    target_concept = concept_id_map[target_id]
                    target_name = target_concept.get("name", target_id)
                    
                    # 在适配后的概念中保留关系
                    if "attributes" not in source_concept:
                        source_concept["attributes"] = {}
                    
                    source_concept["attributes"][rel_type] = target_name
    
    def reverse_adaptation(self, adapted_concept: Dict) -> Optional[Dict]:
        """
        反向适配：将适配后的概念还原为原始概念
        
        参数：
        - adapted_concept: 适配后的概念
        
        返回：
        - 原始概念（如果可逆）
        """
        metadata = adapted_concept.get("adaptation_metadata", {})
        
        if not metadata.get("can_reverse", False):
            return None
        
        original_id = metadata.get("original_concept_id")
        if original_id and original_id in self._adaptation_history:
            return deepcopy(self._adaptation_history[original_id]["original"])
        
        return None
    
    def get_adaptation_history(self) -> Dict:
        """获取适配历史"""
        return {
            "total_adaptations": len(self._adaptation_history),
            "adaptations": list(self._adaptation_history.keys())
        }
    
    def clear_adaptation_history(self):
        """清空适配历史"""
        self._adaptation_history.clear()


__all__ = [
    "ConceptAdapter",
]
