# -*- coding: utf-8 -*-
"""
visual_template_manager.py — 视觉模板管理器（多模态教学基础设施）

功能：
  - 存储从 temporal_association_learner 学到的视觉模板
  - 每个模板：template_id, visual_features, associated_voice_signature, learning_instances
  - 检索：given new visual → find matching templates → recall associated context
  - 支持模板持久化与增量更新

设计原则：
  - 纯特征存储：不存储语义标签（"这是XX"）
  - 统计索引：基于向量相似度检索
  - 关联记忆：视觉模板 ↔ 语音签名 ↔ 鼠标动作的三元组
  - 增量学习：每次匹配更新模板特征（EMA）

复用资产：
  - temporal_association_learner.AssociationPattern
  - numpy 向量运算
"""

import time
import json
import hashlib
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path

__all__ = [
    "VisualTemplate", "VisualTemplateManager",
]


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class VisualTemplate:
    """视觉模板（从学习中提取的视觉-多模态关联）"""
    template_id: str              # 模板唯一标识
    
    # 视觉特征
    visual_features: np.ndarray   # 视觉特征向量（归一化）
    
    # 关联上下文（多模态）
    associated_voice_signature: Optional[np.ndarray] = None  # 关联的语音特征
    associated_mouse_action: Optional[np.ndarray] = None     # 关联的鼠标动作
    
    # 统计量
    learning_instances: int = 0   # 学习实例数（被匹配次数）
    confidence: float = 0.0       # 置信度（0-1）
    
    # 时序信息
    typical_duration_ms: float = 0.0    # 典型持续时间（毫秒）
    first_seen: float = 0.0
    last_seen: float = 0.0
    
    # 元数据
    source_patterns: List[str] = field(default_factory=list)  # 来源 pattern_id 列表
    tags: List[str] = field(default_factory=list)             # 可选标签（用户标注）

    def to_dict(self) -> dict:
        return {
            "template_id": self.template_id,
            "visual_features": self.visual_features.tolist(),
            "associated_voice_signature": self.associated_voice_signature.tolist() if self.associated_voice_signature is not None else None,
            "associated_mouse_action": self.associated_mouse_action.tolist() if self.associated_mouse_action is not None else None,
            "learning_instances": self.learning_instances,
            "confidence": float(self.confidence),
            "typical_duration_ms": float(self.typical_duration_ms),
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "source_patterns": list(self.source_patterns),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VisualTemplate":
        visual_feat = np.array(d.get("visual_features", []), dtype=np.float32)
        voice_sig = d.get("associated_voice_signature")
        mouse_act = d.get("associated_mouse_action")
        
        return cls(
            template_id=d.get("template_id", ""),
            visual_features=visual_feat,
            associated_voice_signature=np.array(voice_sig, dtype=np.float32) if voice_sig else None,
            associated_mouse_action=np.array(mouse_act, dtype=np.float32) if mouse_act else None,
            learning_instances=d.get("learning_instances", 0),
            confidence=d.get("confidence", 0.0),
            typical_duration_ms=d.get("typical_duration_ms", 0.0),
            first_seen=d.get("first_seen", 0.0),
            last_seen=d.get("last_seen", 0.0),
            source_patterns=d.get("source_patterns", []),
            tags=d.get("tags", []),
        )


# =====================================================================
# 视觉模板管理器
# =====================================================================

class VisualTemplateManager:
    """
    视觉模板管理器（多模态关联记忆）。

    核心能力：
      1. 从 AssociationPattern 提取视觉模板
      2. 视觉特征检索：given new visual → find matching templates
      3. 召回关联上下文：visual → voice_signature + mouse_action
      4. 增量更新：每次匹配更新模板特征
      5. 持久化：保存/加载模板库

    使用场景：
      - 教学阶段：从学习到的模式中提取视觉模板
      - 应用阶段：看到相似视觉场景时召回关联的语音/动作模式
    """

    def __init__(self, similarity_threshold: float = 0.75,
                 min_confidence: float = 0.3,
                 max_templates: int = 1000):
        """
        Args:
            similarity_threshold: 模板匹配相似度阈值
            min_confidence: 最小置信度（低于此值的模板不返回）
            max_templates: 最大模板数（超过时淘汰低置信度模板）
        """
        self.similarity_threshold = similarity_threshold
        self.min_confidence = min_confidence
        self.max_templates = max_templates

        # 模板库
        self._templates: List[VisualTemplate] = []

        # 统计
        self.total_templates_created = 0
        self.total_template_matches = 0
        self.total_retrievals = 0

    # ---- 模板创建 ----

    def add_from_pattern(self, pattern: Any) -> VisualTemplate:
        """
        从 AssociationPattern 创建视觉模板。

        Args:
            pattern: AssociationPattern 实例

        Returns:
            创建或更新的 VisualTemplate
        """
        # 检查是否已存在相似模板
        existing = self._find_similar_template(pattern.visual_template)
        
        if existing is not None:
            # 更新已有模板
            self._update_template(existing, pattern)
            self.total_template_matches += 1
            return existing
        else:
            # 创建新模板
            template = self._create_template_from_pattern(pattern)
            self._templates.append(template)
            self.total_templates_created += 1
            
            # 检查容量限制
            self._enforce_capacity_limit()
            
            return template

    def _create_template_from_pattern(self, pattern: Any) -> VisualTemplate:
        """从 AssociationPattern 创建新模板"""
        template_id = self._generate_template_id(pattern.visual_template)
        
        template = VisualTemplate(
            template_id=template_id,
            visual_features=pattern.visual_template.copy(),
            associated_voice_signature=pattern.voice_signature.copy(),
            associated_mouse_action=pattern.mouse_action.copy(),
            learning_instances=pattern.co_occurrence_count,
            confidence=pattern.confidence,
            typical_duration_ms=(pattern.voice_to_mouse_dt + pattern.action_to_visual_dt) * 1000,
            first_seen=pattern.first_seen,
            last_seen=pattern.last_seen,
            source_patterns=[pattern.pattern_id],
        )
        
        return template

    def _update_template(self, template: VisualTemplate, pattern: Any):
        """更新已有模板（增量学习）"""
        alpha = 0.3  # EMA 系数
        
        # 更新统计量
        template.learning_instances += pattern.co_occurrence_count
        template.last_seen = pattern.last_seen
        
        # 更新置信度（加权平均）
        total_weight = template.learning_instances
        template.confidence = (template.confidence * (total_weight - pattern.co_occurrence_count) + 
                              pattern.confidence * pattern.co_occurrence_count) / total_weight
        
        # 更新特征（EMA）
        template.visual_features = (alpha * pattern.visual_template + 
                                   (1 - alpha) * template.visual_features)
        
        if template.associated_voice_signature is not None:
            template.associated_voice_signature = (alpha * pattern.voice_signature + 
                                                  (1 - alpha) * template.associated_voice_signature)
        
        if template.associated_mouse_action is not None:
            template.associated_mouse_action = (alpha * pattern.mouse_action + 
                                               (1 - alpha) * template.associated_mouse_action)
        
        # 更新持续时间
        new_duration = (pattern.voice_to_mouse_dt + pattern.action_to_visual_dt) * 1000
        template.typical_duration_ms = (alpha * new_duration + 
                                       (1 - alpha) * template.typical_duration_ms)
        
        # 记录来源
        if pattern.pattern_id not in template.source_patterns:
            template.source_patterns.append(pattern.pattern_id)

    def _find_similar_template(self, visual_features: np.ndarray) -> Optional[VisualTemplate]:
        """查找相似模板"""
        best_match = None
        best_similarity = 0.0
        
        for template in self._templates:
            sim = self._cosine_similarity(visual_features, template.visual_features)
            if sim > best_similarity:
                best_similarity = sim
                best_match = template
        
        if best_match is not None and best_similarity >= self.similarity_threshold:
            return best_match
        
        return None

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """余弦相似度"""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a < 1e-6 or norm_b < 1e-6:
            return 0.0
        
        return float(np.dot(a, b) / (norm_a * norm_b))

    @staticmethod
    def _generate_template_id(visual_features: np.ndarray) -> str:
        """生成模板唯一标识"""
        feat_bytes = visual_features.tobytes()
        hash_hex = hashlib.sha256(feat_bytes).hexdigest()[:12]
        return f"tpl_{hash_hex}"

    def _enforce_capacity_limit(self):
        """强制容量限制（淘汰低置信度模板）"""
        if len(self._templates) <= self.max_templates:
            return
        
        # 按置信度排序，保留前 max_templates 个
        self._templates.sort(key=lambda t: t.confidence, reverse=True)
        self._templates = self._templates[:self.max_templates]

    # ---- 检索接口 ----

    def retrieve(self, visual_features: np.ndarray, 
                top_k: int = 5) -> List[Tuple[VisualTemplate, float]]:
        """
        根据视觉特征检索匹配的模板。

        Args:
            visual_features: 查询视觉特征向量
            top_k: 返回前 k 个最相似的模板

        Returns:
            [(template, similarity), ...] 列表（按相似度降序）
        """
        self.total_retrievals += 1
        
        similarities = []
        for template in self._templates:
            if template.confidence < self.min_confidence:
                continue
            
            sim = self._cosine_similarity(visual_features, template.visual_features)
            similarities.append((template, sim))
        
        # 按相似度降序排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]

    def retrieve_with_context(self, visual_features: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        检索模板并返回完整的关联上下文。

        Args:
            visual_features: 查询视觉特征向量

        Returns:
            {
                "template": VisualTemplate,
                "similarity": float,
                "voice_signature": np.ndarray,
                "mouse_action": np.ndarray,
                "confidence": float,
            } 或 None
        """
        results = self.retrieve(visual_features, top_k=1)
        
        if not results:
            return None
        
        template, similarity = results[0]
        
        if similarity < self.similarity_threshold:
            return None
        
        return {
            "template": template,
            "similarity": similarity,
            "voice_signature": template.associated_voice_signature,
            "mouse_action": template.associated_mouse_action,
            "confidence": template.confidence,
            "typical_duration_ms": template.typical_duration_ms,
        }

    # ---- 管理接口 ----

    def get_template_by_id(self, template_id: str) -> Optional[VisualTemplate]:
        """根据 template_id 获取模板"""
        for template in self._templates:
            if template.template_id == template_id:
                return template
        return None

    def get_all_templates(self, min_confidence: Optional[float] = None) -> List[VisualTemplate]:
        """
        获取所有模板。

        Args:
            min_confidence: 最小置信度过滤（None = 使用默认值）

        Returns:
            模板列表（按置信度降序）
        """
        threshold = min_confidence if min_confidence is not None else self.min_confidence
        
        filtered = [t for t in self._templates if t.confidence >= threshold]
        filtered.sort(key=lambda t: t.confidence, reverse=True)
        
        return filtered

    def remove_template(self, template_id: str) -> bool:
        """删除模板"""
        for i, template in enumerate(self._templates):
            if template.template_id == template_id:
                self._templates.pop(i)
                return True
        return False

    def clear(self):
        """清空所有模板"""
        self._templates.clear()

    # ---- 持久化 ----

    def save(self, filepath: str):
        """
        保存模板库到文件。

        Args:
            filepath: JSON 文件路径
        """
        data = {
            "version": "1.0",
            "timestamp": time.time(),
            "stats": self.get_stats(),
            "templates": [t.to_dict() for t in self._templates],
        }
        
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load(self, filepath: str) -> bool:
        """
        从文件加载模板库。

        Args:
            filepath: JSON 文件路径

        Returns:
            成功返回 True，失败返回 False
        """
        try:
            path = Path(filepath)
            if not path.exists():
                return False
            
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 加载模板
            self._templates.clear()
            for tpl_dict in data.get("templates", []):
                template = VisualTemplate.from_dict(tpl_dict)
                self._templates.append(template)
            
            return True
        
        except Exception:
            return False

    # ---- 统计 ----

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "total_templates": len(self._templates),
            "total_templates_created": self.total_templates_created,
            "total_template_matches": self.total_template_matches,
            "total_retrievals": self.total_retrievals,
            "high_confidence_templates": len([t for t in self._templates if t.confidence >= 0.7]),
            "avg_confidence": np.mean([t.confidence for t in self._templates]) if self._templates else 0.0,
            "avg_learning_instances": np.mean([t.learning_instances for t in self._templates]) if self._templates else 0.0,
        }

    def to_dict(self) -> dict:
        """序列化为 dict"""
        return {
            "stats": self.get_stats(),
            "templates": [t.to_dict() for t in self._templates],
        }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """视觉模板管理器自测"""
    print("\n[TEST] visual_template_manager.py — 视觉模板管理器")

    # T1: 数据结构
    print("  T1: VisualTemplate 数据结构")
    template = VisualTemplate(
        template_id="test",
        visual_features=np.array([0.5] * 18),
        associated_voice_signature=np.array([0.2] * 10),
        learning_instances=5,
        confidence=0.8,
    )
    assert template.confidence == 0.8
    d = template.to_dict()
    assert d["learning_instances"] == 5
    template2 = VisualTemplate.from_dict(d)
    assert template2.template_id == "test"
    print("  [PASS] VisualTemplate 序列化正确")

    # T2: 管理器创建
    print("  T2: 管理器创建")
    manager = VisualTemplateManager()
    assert manager.similarity_threshold == 0.75
    assert len(manager._templates) == 0
    print("  [PASS] 管理器创建成功")

    # T3: 从模式添加模板
    print("  T3: 从 AssociationPattern 添加模板")
    from temporal_association_learner import AssociationPattern
    
    pattern1 = AssociationPattern(
        pattern_id="pat_001",
        voice_signature=np.array([0.1] * 10),
        mouse_action=np.array([0.2] * 8),
        visual_template=np.array([0.3] * 18),
        co_occurrence_count=3,
        confidence=0.75,
        first_seen=time.time(),
        last_seen=time.time(),
    )
    
    template1 = manager.add_from_pattern(pattern1)
    assert template1 is not None
    assert template1.learning_instances == 3
    assert template1.confidence == 0.75
    assert len(manager._templates) == 1
    print(f"  [PASS] 添加模板: id={template1.template_id}, instances={template1.learning_instances}")

    # T4: 相似模板匹配（增量更新）
    print("  T4: 相似模板匹配（应更新而非新建）")
    pattern2 = AssociationPattern(
        pattern_id="pat_002",
        voice_signature=np.array([0.12] * 10),  # 相似
        mouse_action=np.array([0.22] * 8),      # 相似
        visual_template=np.array([0.31] * 18),  # 相似
        co_occurrence_count=2,
        confidence=0.80,
        first_seen=time.time(),
        last_seen=time.time(),
    )
    
    template2 = manager.add_from_pattern(pattern2)
    assert template2.template_id == template1.template_id, "应匹配到第一个模板"
    assert template2.learning_instances == 5, f"实例数应累加: {template2.learning_instances}"
    assert len(manager._templates) == 1, "不应创建新模板"
    print(f"  [PASS] 更新模板: instances={template2.learning_instances}, confidence={template2.confidence:.3f}")

    # T5: 不同模板（应创建新模板）
    print("  T5: 不同模板（应创建新模板）")
    # 创建完全不同的视觉特征（使用正交向量）
    visual_different = np.zeros(18)
    visual_different[0] = 1.0  # 第一个模板在后面维度
    visual_different = visual_different / np.linalg.norm(visual_different)
    
    pattern3 = AssociationPattern(
        pattern_id="pat_003",
        voice_signature=np.array([1.0, 0.0] + [0.0]*8),   # 完全不同
        mouse_action=np.array([1.0, 0.0] + [0.0]*6),       # 完全不同
        visual_template=visual_different,                   # 完全不同
        co_occurrence_count=1,
        confidence=0.60,
        first_seen=time.time(),
        last_seen=time.time(),
    )
    
    template3 = manager.add_from_pattern(pattern3)
    assert template3.template_id != template1.template_id, "应创建新模板"
    assert len(manager._templates) == 2, f"应有 2 个模板: {len(manager._templates)}"
    print(f"  [PASS] 创建新模板: id={template3.template_id}, total={len(manager._templates)}")

    # T6: 检索接口
    print("  T6: 视觉特征检索")
    query_visual = np.array([0.32] * 18)  # 与 template1 相似
    results = manager.retrieve(query_visual, top_k=2)
    
    assert len(results) > 0, "应找到匹配模板"
    best_template, best_sim = results[0]
    assert best_sim > 0.9, f"相似度应很高: {best_sim:.3f}"
    print(f"  [PASS] 检索到 {len(results)} 个模板, 最高相似度={best_sim:.3f}")

    # T7: 召回关联上下文
    print("  T7: 召回关联上下文")
    context = manager.retrieve_with_context(query_visual)
    
    assert context is not None, "应返回上下文"
    assert context["voice_signature"] is not None
    assert context["mouse_action"] is not None
    assert context["confidence"] > 0.6
    print(f"  [PASS] 召回上下文: confidence={context['confidence']:.3f}, "
          f"similarity={context['similarity']:.3f}")

    # T8: 模板管理
    print("  T8: 模板管理接口")
    all_templates = manager.get_all_templates(min_confidence=0.5)
    assert len(all_templates) >= 1
    print(f"  [PASS] 获取所有模板: {len(all_templates)} 个（confidence≥0.5）")
    
    template_by_id = manager.get_template_by_id(template1.template_id)
    assert template_by_id is not None
    assert template_by_id.template_id == template1.template_id
    print(f"  [PASS] 按 ID 查询模板成功")

    # T9: 持久化
    print("  T9: 持久化（保存/加载）")
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_path = f.name
    
    try:
        manager.save(temp_path)
        print(f"  [INFO] 保存到: {temp_path}")
        
        manager2 = VisualTemplateManager()
        success = manager2.load(temp_path)
        assert success, "加载应成功"
        assert len(manager2._templates) == len(manager._templates), "模板数量应一致"
        print(f"  [PASS] 持久化成功: 保存并加载 {len(manager2._templates)} 个模板")
    finally:
        import os
        if os.path.exists(temp_path):
            os.unlink(temp_path)

    # T10: 容量限制
    print("  T10: 容量限制")
    manager3 = VisualTemplateManager(max_templates=3)
    
    # 添加 5 个模板（特征差异足够大，避免合并）
    for i in range(5):
        # 创建正交向量确保不会合并
        visual_vec = np.zeros(18)
        visual_vec[i % 18] = 1.0
        visual_vec = visual_vec / np.linalg.norm(visual_vec)
        
        pattern = AssociationPattern(
            pattern_id=f"pat_{i}",
            voice_signature=np.array([float(i)] * 10) / 10.0,
            mouse_action=np.array([float(i)] * 8) / 10.0,
            visual_template=visual_vec,
            co_occurrence_count=1,
            confidence=0.5 + i * 0.1,
            first_seen=time.time(),
            last_seen=time.time(),
        )
        manager3.add_from_pattern(pattern)
    
    assert len(manager3._templates) <= 3, f"应限制在 3 个模板: {len(manager3._templates)}"
    # 应保留高置信度的（前3个：0.9, 0.8, 0.7）
    min_conf = min(t.confidence for t in manager3._templates)
    max_conf = max(t.confidence for t in manager3._templates)
    assert min_conf >= 0.6, f"应淘汰低置信度模板: min_conf={min_conf:.2f}"
    print(f"  [PASS] 容量限制生效: {len(manager3._templates)} 个模板, confidence范围=[{min_conf:.2f}, {max_conf:.2f}]")

    # T11: 统计接口
    print("  T11: 统计接口")
    stats = manager.get_stats()
    assert "total_templates" in stats
    assert "avg_confidence" in stats
    print(f"  [PASS] 统计: {stats}")

    print("\n  [PASS] visual_template_manager 自测通过 (11 checks)")


if __name__ == "__main__":
    _test()
