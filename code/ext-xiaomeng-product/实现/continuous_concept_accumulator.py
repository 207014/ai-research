"""
Phase E9: 持续概念积累器

实现终身学习：增量学习、防遗忘、自动去重、质量提升
"""

from typing import List, Dict, Optional, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np
import json
import hashlib


@dataclass
class Concept:
    """概念"""
    concept_id: str
    name: str
    type: str  # action, rule, strategy, meta
    abstraction_level: int  # 1-4
    quality: float  # 0.0-1.0
    usage_count: int
    success_count: int
    created_at: int
    last_used_at: int
    attributes: Dict
    relations: List[str] = field(default_factory=list)  # 关联的其他概念ID
    evidence: List[Dict] = field(default_factory=list)  # 支持证据
    
    def get_success_rate(self) -> float:
        """获取成功率"""
        if self.usage_count == 0:
            return 0.0
        return self.success_count / self.usage_count
    
    def get_hash(self) -> str:
        """获取概念哈希（用于去重）"""
        # 基于类型、名称、属性计算哈希
        content = json.dumps({
            'type': self.type,
            'name': self.name,
            'attributes': sorted(self.attributes.items())
        }, sort_keys=True)
        return hashlib.md5(content.encode()).hexdigest()


class ContinuousConceptAccumulator:
    """
    持续概念积累器
    
    核心机制：
    1. 增量学习：
       - 新概念持续添加
       - 已有概念持续强化
       - 不覆盖旧知识
    
    2. 防遗忘：
       - 重要性加权保留
       - 定期复习机制
       - 渐进式遗忘（低质量概念）
    
    3. 自动去重：
       - 内容哈希去重
       - 相似概念合并
       - 保留质量更高的版本
    
    4. 质量提升：
       - 使用反馈更新质量
       - 证据累积提升置信度
       - 自动淘汰低质量概念
    """
    
    def __init__(self, max_concepts: int = 10000):
        self.max_concepts = max_concepts
        
        # 概念存储
        self.concepts: Dict[str, Concept] = {}  # concept_id -> Concept
        self.concept_by_hash: Dict[str, str] = {}  # hash -> concept_id
        
        # 索引
        self.concepts_by_type: Dict[str, Set[str]] = defaultdict(set)
        self.concepts_by_level: Dict[int, Set[str]] = defaultdict(set)
        
        # 统计
        self.total_added = 0
        self.total_merged = 0
        self.total_removed = 0
        self.total_strengthened = 0
        
    def add_concept(
        self,
        name: str,
        concept_type: str,
        abstraction_level: int,
        quality: float,
        attributes: Dict,
        cycle: int,
        evidence: Optional[List[Dict]] = None
    ) -> Tuple[str, bool]:
        """
        添加概念（增量学习）
        
        返回：(concept_id, is_new)
        - is_new=True: 新概念
        - is_new=False: 与已有概念合并
        """
        # 创建临时概念用于去重
        temp_concept = Concept(
            concept_id="temp",
            name=name,
            type=concept_type,
            abstraction_level=abstraction_level,
            quality=quality,
            usage_count=0,
            success_count=0,
            created_at=cycle,
            last_used_at=cycle,
            attributes=attributes,
            evidence=evidence or []
        )
        
        concept_hash = temp_concept.get_hash()
        
        # 检查是否已存在
        if concept_hash in self.concept_by_hash:
            # 已存在，合并
            existing_id = self.concept_by_hash[concept_hash]
            self._merge_concept(existing_id, temp_concept, cycle)
            self.total_merged += 1
            return existing_id, False
        
        # 新概念
        concept_id = f"concept_{self.total_added}"
        temp_concept.concept_id = concept_id
        
        # 存储
        self.concepts[concept_id] = temp_concept
        self.concept_by_hash[concept_hash] = concept_id
        
        # 索引
        self.concepts_by_type[concept_type].add(concept_id)
        self.concepts_by_level[abstraction_level].add(concept_id)
        
        self.total_added += 1
        
        # 容量管理
        if len(self.concepts) > self.max_concepts:
            self._prune_low_quality_concepts()
        
        return concept_id, True
    
    def _merge_concept(self, existing_id: str, new_concept: Concept, cycle: int):
        """合并概念（防遗忘 + 质量提升）"""
        existing = self.concepts[existing_id]
        
        # 更新质量（加权平均，偏向质量更高的）
        if new_concept.quality > existing.quality:
            # 新概念质量更高，更多权重
            existing.quality = 0.7 * new_concept.quality + 0.3 * existing.quality
        else:
            # 已有概念质量更高，保持
            existing.quality = 0.3 * new_concept.quality + 0.7 * existing.quality
        
        # 更新最后使用时间（防遗忘）
        existing.last_used_at = cycle
        
        # 合并证据
        existing.evidence.extend(new_concept.evidence)
        
        # 合并属性（保留质量更高版本的属性）
        if new_concept.quality > existing.quality:
            for key, value in new_concept.attributes.items():
                if key not in existing.attributes:
                    existing.attributes[key] = value
        
        self.total_strengthened += 1
    
    def use_concept(self, concept_id: str, success: bool, cycle: int) -> bool:
        """
        使用概念并更新统计（质量提升）
        
        返回：是否成功更新
        """
        if concept_id not in self.concepts:
            return False
        
        concept = self.concepts[concept_id]
        concept.usage_count += 1
        if success:
            concept.success_count += 1
        
        # 更新质量（基于成功率）
        success_rate = concept.get_success_rate()
        # 使用指数移动平均，逐步更新质量
        concept.quality = 0.9 * concept.quality + 0.1 * success_rate
        
        # 更新最后使用时间
        concept.last_used_at = cycle
        
        return True
    
    def get_concept(self, concept_id: str) -> Optional[Concept]:
        """获取概念"""
        return self.concepts.get(concept_id)
    
    def get_concepts_by_type(self, concept_type: str) -> List[Concept]:
        """按类型获取概念"""
        concept_ids = self.concepts_by_type.get(concept_type, set())
        return [self.concepts[cid] for cid in concept_ids if cid in self.concepts]
    
    def get_concepts_by_level(self, level: int) -> List[Concept]:
        """按抽象层次获取概念"""
        concept_ids = self.concepts_by_level.get(level, set())
        return [self.concepts[cid] for cid in concept_ids if cid in self.concepts]
    
    def get_high_quality_concepts(self, min_quality: float = 0.7) -> List[Concept]:
        """获取高质量概念"""
        return [
            c for c in self.concepts.values()
            if c.quality >= min_quality
        ]
    
    def _prune_low_quality_concepts(self):
        """
        修剪低质量概念（防止无限增长）
        
        策略：
        1. 优先移除质量<0.3的概念
        2. 优先移除长时间未使用的概念
        3. 保留高抽象层次的概念
        """
        if len(self.concepts) <= self.max_concepts:
            return
        
        # 计算每个概念的保留得分
        scores = {}
        for concept_id, concept in self.concepts.items():
            # 基础得分 = 质量
            score = concept.quality
            
            # 奖励高抽象层次
            score += concept.abstraction_level * 0.1
            
            # 奖励最近使用
            # （假设current_cycle可以从外部传入，这里简化）
            
            # 奖励使用频率
            score += min(1.0, concept.usage_count / 100) * 0.2
            
            scores[concept_id] = score
        
        # 排序，移除得分最低的
        sorted_concepts = sorted(scores.items(), key=lambda x: x[1])
        num_to_remove = len(self.concepts) - int(self.max_concepts * 0.9)
        
        for concept_id, _ in sorted_concepts[:num_to_remove]:
            self._remove_concept(concept_id)
    
    def _remove_concept(self, concept_id: str):
        """移除概念"""
        if concept_id not in self.concepts:
            return
        
        concept = self.concepts[concept_id]
        
        # 从索引中移除
        self.concepts_by_type[concept.type].discard(concept_id)
        self.concepts_by_level[concept.abstraction_level].discard(concept_id)
        
        # 从哈希映射中移除
        concept_hash = concept.get_hash()
        if concept_hash in self.concept_by_hash:
            del self.concept_by_hash[concept_hash]
        
        # 从主存储中移除
        del self.concepts[concept_id]
        
        self.total_removed += 1
    
    def add_relation(self, concept_id1: str, concept_id2: str):
        """添加概念关系"""
        if concept_id1 in self.concepts and concept_id2 in self.concepts:
            if concept_id2 not in self.concepts[concept_id1].relations:
                self.concepts[concept_id1].relations.append(concept_id2)
            if concept_id1 not in self.concepts[concept_id2].relations:
                self.concepts[concept_id2].relations.append(concept_id1)
    
    def get_related_concepts(self, concept_id: str) -> List[Concept]:
        """获取相关概念"""
        if concept_id not in self.concepts:
            return []
        
        related_ids = self.concepts[concept_id].relations
        return [self.concepts[rid] for rid in related_ids if rid in self.concepts]
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        if not self.concepts:
            return {
                'total_concepts': 0,
                'by_type': {},
                'by_level': {},
                'avg_quality': 0.0,
                'total_added': self.total_added,
                'total_merged': self.total_merged,
                'total_removed': self.total_removed,
            }
        
        by_type = {
            t: len(ids) for t, ids in self.concepts_by_type.items()
        }
        
        by_level = {
            level: len(ids) for level, ids in self.concepts_by_level.items()
        }
        
        qualities = [c.quality for c in self.concepts.values()]
        
        return {
            'total_concepts': len(self.concepts),
            'by_type': by_type,
            'by_level': by_level,
            'avg_quality': np.mean(qualities) if qualities else 0.0,
            'min_quality': np.min(qualities) if qualities else 0.0,
            'max_quality': np.max(qualities) if qualities else 0.0,
            'total_added': self.total_added,
            'total_merged': self.total_merged,
            'total_removed': self.total_removed,
            'total_strengthened': self.total_strengthened,
            'merge_rate': self.total_merged / max(1, self.total_added),
        }
    
    def get_growth_curve(self) -> List[Tuple[int, int]]:
        """获取成长曲线（用于可视化）"""
        # 简化版本：返回当前状态
        return [(self.total_added, len(self.concepts))]


if __name__ == "__main__":
    # 演示
    print("=== 测试持续概念积累器 ===\n")
    
    accumulator = ContinuousConceptAccumulator(max_concepts=50)
    
    # 模拟100个周期的学习
    for cycle in range(100):
        # 每个周期添加1-3个概念
        num_concepts = np.random.randint(1, 4)
        
        for i in range(num_concepts):
            # 随机概念
            concept_type = np.random.choice(['action', 'rule', 'strategy', 'meta'])
            level = np.random.randint(1, 5)
            quality = np.random.uniform(0.3, 0.9)
            
            # 有30%概率是重复概念（测试去重）
            if np.random.random() < 0.3 and accumulator.total_added > 0:
                name = f"concept_{np.random.randint(0, max(1, accumulator.total_added // 2))}"
            else:
                name = f"concept_{accumulator.total_added}"
            
            concept_id, is_new = accumulator.add_concept(
                name=name,
                concept_type=concept_type,
                abstraction_level=level,
                quality=quality,
                attributes={'value': np.random.random()},
                cycle=cycle
            )
            
            if is_new and cycle % 20 == 0:
                print(f"周期 {cycle}: 添加新概念 {concept_id} (类型={concept_type}, 层次={level}, 质量={quality:.2f})")
        
        # 随机使用一些概念
        if accumulator.concepts:
            for _ in range(np.random.randint(0, 3)):
                concept_id = np.random.choice(list(accumulator.concepts.keys()))
                success = np.random.random() > 0.3
                accumulator.use_concept(concept_id, success, cycle)
    
    # 统计
    stats = accumulator.get_statistics()
    print("\n### 统计信息")
    print(f"当前概念数: {stats['total_concepts']}")
    print(f"累计添加: {stats['total_added']}")
    print(f"累计合并: {stats['total_merged']} (去重率={stats['merge_rate']:.1%})")
    print(f"累计移除: {stats['total_removed']}")
    print(f"累计强化: {stats['total_strengthened']}")
    print(f"平均质量: {stats['avg_quality']:.2f}")
    print(f"质量范围: [{stats['min_quality']:.2f}, {stats['max_quality']:.2f}]")
    
    print("\n按类型分布:")
    for ctype, count in stats['by_type'].items():
        print(f"  {ctype}: {count}")
    
    print("\n按层次分布:")
    for level, count in sorted(stats['by_level'].items()):
        print(f"  L{level}: {count}")
    
    # 高质量概念
    high_quality = accumulator.get_high_quality_concepts(min_quality=0.7)
    print(f"\n高质量概念(≥0.7): {len(high_quality)}")
    for concept in high_quality[:5]:
        print(f"  - {concept.name}: 质量={concept.quality:.2f}, 使用={concept.usage_count}, 成功率={concept.get_success_rate():.2f}")
