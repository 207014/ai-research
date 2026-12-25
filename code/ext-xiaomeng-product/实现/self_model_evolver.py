"""
DN-Growth 通用智能 — Self-Model Evolver (自我模型演化器)

革命性突破：自我模型不再是静态的能力清单，而是可以动态演化的认知地图

核心能力：
1. 发现新的能力维度（从观察中）
2. 分解能力为子能力
3. 组合子能力为新能力
4. 重构能力关系图
5. 推理未知的未知（"不知道自己不知道什么"）
"""

from dataclasses import dataclass
from typing import Dict, List, Set, Optional
from self_model import SelfModel, CapabilityAssessment
import time


@dataclass
class CapabilityRelation:
    """能力关系"""
    parent: str                      # 父能力
    children: List[str]              # 子能力
    relation_type: str               # "decomposition" | "composition" | "prerequisite"
    confidence: float


@dataclass
class EvolutionEvent:
    """演化事件"""
    event_type: str                  # "discover" | "decompose" | "compose" | "reframe"
    target: str
    changes: Dict
    rationale: str
    timestamp: float


class SelfModelEvolver:
    """
    自我模型演化器：让自我模型动态演化
    
    核心能力：
    1. 发现新的能力维度
    2. 分解能力为子能力
    3. 组合子能力为新能力
    4. 重构能力关系图
    5. 推理未知的未知
    """
    
    def __init__(self, self_model: SelfModel):
        self._self_model = self_model
        
        # 能力关系图
        self._capability_relations: List[CapabilityRelation] = []
        
        # 演化历史
        self._evolution_history: List[EvolutionEvent] = []
        
        # 已知的能力维度
        self._known_dimensions: Set[str] = set()
    
    def discover_capability_dimension(
        self,
        observations: List,
        domain: str,
    ) -> Optional[str]:
        """
        从观察中发现新的能力维度
        
        例如：发现"pattern_recognition"是一个独立的能力
        """
        # 简化版：基于domain生成新维度
        new_dimension = f"{domain}_capability"
        
        if new_dimension not in self._known_dimensions:
            self._known_dimensions.add(new_dimension)
            
            # 初始化该能力
            self._self_model.update_capability(new_dimension, success=False)
            
            # 记录演化事件
            event = EvolutionEvent(
                event_type="discover",
                target=new_dimension,
                changes={"action": "added_dimension"},
                rationale=f"从'{domain}'的观察中发现新能力维度",
                timestamp=time.time(),
            )
            self._evolution_history.append(event)
            
            return new_dimension
        
        return None
    
    def decompose_capability(
        self,
        capability: str,
        sub_capabilities: List[str],
    ) -> bool:
        """
        分解能力为子能力
        
        例如：file_operations → [read, write, search]
        """
        # 添加关系
        relation = CapabilityRelation(
            parent=capability,
            children=sub_capabilities,
            relation_type="decomposition",
            confidence=0.8,
        )
        self._capability_relations.append(relation)
        
        # 初始化子能力
        for sub_cap in sub_capabilities:
            if sub_cap not in self._known_dimensions:
                self._known_dimensions.add(sub_cap)
                self._self_model.update_capability(sub_cap, success=False)
        
        # 记录演化事件
        event = EvolutionEvent(
            event_type="decompose",
            target=capability,
            changes={
                "sub_capabilities": sub_capabilities,
            },
            rationale=f"将'{capability}'分解为更细粒度的子能力",
            timestamp=time.time(),
        )
        self._evolution_history.append(event)
        
        return True
    
    def compose_capability(
        self,
        sub_capabilities: List[str],
        new_capability: str,
    ) -> bool:
        """
        组合子能力为新能力
        
        例如：[read, pattern_match] → log_analysis
        """
        # 添加关系
        relation = CapabilityRelation(
            parent=new_capability,
            children=sub_capabilities,
            relation_type="composition",
            confidence=0.7,
        )
        self._capability_relations.append(relation)
        
        # 初始化新能力
        if new_capability not in self._known_dimensions:
            self._known_dimensions.add(new_capability)
            
            # 新能力的初始水平 = 子能力的平均水平
            sub_levels = [
                self._self_model.assess_capability(sub_cap)
                for sub_cap in sub_capabilities
            ]
            initial_level = sum(sub_levels) / len(sub_levels) if sub_levels else 0.0
            
            # 简化：手动设置初始水平
            for _ in range(int(initial_level * 10)):
                self._self_model.update_capability(new_capability, success=True)
        
        # 记录演化事件
        event = EvolutionEvent(
            event_type="compose",
            target=new_capability,
            changes={
                "from_sub_capabilities": sub_capabilities,
            },
            rationale=f"组合 {sub_capabilities} 形成新能力'{new_capability}'",
            timestamp=time.time(),
        )
        self._evolution_history.append(event)
        
        return True
    
    def reframe_capability_structure(self) -> Dict:
        """
        重构能力结构
        
        基于当前的能力关系图，重新组织能力层次
        """
        # 简化版：返回当前的能力层次
        hierarchy = self._build_capability_hierarchy()
        
        event = EvolutionEvent(
            event_type="reframe",
            target="capability_structure",
            changes={"hierarchy": hierarchy},
            rationale="重新组织能力层次结构",
            timestamp=time.time(),
        )
        self._evolution_history.append(event)
        
        return hierarchy
    
    def _build_capability_hierarchy(self) -> Dict:
        """构建能力层次结构"""
        hierarchy = {}
        
        for relation in self._capability_relations:
            if relation.parent not in hierarchy:
                hierarchy[relation.parent] = []
            hierarchy[relation.parent].extend(relation.children)
        
        return hierarchy
    
    def reason_about_unknown_unknowns(self) -> List[str]:
        """
        推理未知的未知
        
        基于已知的能力关系，推理可能存在但尚未发现的能力
        """
        # 简化版：基于能力图推理
        potential_unknowns = []
        
        # 查找没有子能力的叶子节点（可能可以进一步分解）
        all_capabilities = set(self._self_model.capabilities.keys())
        
        for cap in all_capabilities:
            # 如果能力低 (<0.5) 且没有分解，可能是未知的复杂能力
            level = self._self_model.assess_capability(cap)
            has_decomposition = any(
                r.parent == cap and r.relation_type == "decomposition"
                for r in self._capability_relations
            )
            
            if level < 0.5 and not has_decomposition:
                potential_unknowns.append(f"{cap}_unknown_sub_aspects")
        
        return potential_unknowns
    
    def get_capability_graph(self) -> Dict:
        """获取能力关系图"""
        return {
            "nodes": list(self._known_dimensions),
            "edges": [
                {
                    "from": r.parent,
                    "to": child,
                    "type": r.relation_type,
                }
                for r in self._capability_relations
                for child in r.children
            ],
        }
    
    def get_evolution_stats(self) -> Dict:
        """获取演化统计"""
        event_types = {}
        for event in self._evolution_history:
            event_types[event.event_type] = event_types.get(event.event_type, 0) + 1
        
        return {
            "total_evolutions": len(self._evolution_history),
            "known_dimensions": len(self._known_dimensions),
            "capability_relations": len(self._capability_relations),
            "event_types": event_types,
        }
    
    def get_evolution_history(self) -> List[Dict]:
        """获取演化历史（用于分析）"""
        return [
            {
                "event_type": e.event_type,
                "target": e.target,
                "changes": e.changes,
                "rationale": e.rationale,
                "timestamp": e.timestamp,
            }
            for e in self._evolution_history
        ]
