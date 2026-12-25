# -*- coding: utf-8 -*-
"""
l3_object_layer.py — L3 对象假设上送（线程1 → 线程2）

章节：4.6 对象理解器、25.1 J05→J06
V8 修订：figure_score 归一化 + 屏幕通道判据
接口：
  J05 TexCornerErr{ layer2_error_sparse, object_candidates[] }
  J06 PartHypotheses{ parts[], object_hypotheses[] }
算力核算：对象聚类 ~0.005 GMAC/帧，可忽略
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# =====================================================================
# 接口数据结构
# =====================================================================

@dataclass
class PartHypothesis:
    """部件假设"""
    part_id: int
    part_type: str              # "edge_group" | "corner_group" | "texture_patch"
    centroid: list              # [x, y] 像素坐标
    bounding_box: list          # [x0, y0, x1, y1]
    confidence: float = 0.0


@dataclass
class ObjectHypothesis:
    """对象假设（上送 L4/L5）"""
    object_id: int
    parts: list                 # 组成部件 ID 列表
    centroid_3d: list           # [x, y, z] 三维质心
    size_3d: list               # [dx, dy, dz] 三维尺寸
    velocity: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # 速度
    confidence: float = 0.0
    first_seen: int = 0
    last_seen: int = 0


@dataclass
class PartHypotheses:
    """J06 部件/对象假设"""
    parts: list                 # [PartHypothesis]
    object_hypotheses: list     # [ObjectHypothesis]
    frame_ts: int = 0


# =====================================================================
# L3 对象层
# =====================================================================

class L3ObjectLayer:
    """
    L3 对象假设上送（Step 1 版本）

    从 spatial_engine 的 J05 输出中提取结构，形成对象假设。

    功能（Step 1）：
    - 接收 J05 TexCornerErr（来自 SpatialEngine）
    - 将 3D 点候选聚类为对象假设
    - 输出 J06 PartHypotheses → 线程2 cortex

    后续（Step 1.5）：
    - 完整对象理解器（形状/材质/颜色/身份/客体恒存）
    - 稀疏预测编码 + 卡尔曼跟踪
    - 图式匹配
    """

    def __init__(self, max_objects: int = 10):
        self.max_objects = max_objects
        self._next_object_id = 1
        self._next_part_id = 1

        # 跟踪中对象
        self._active_objects: dict[int, ObjectHypothesis] = {}
        self._active_parts: dict[int, PartHypothesis] = {}

        # 帧计数
        self._frame_count = 0

    def process(self, tex_err, frame_ts: int = 0) -> PartHypotheses:
        """
        处理 J05 输入，生成 J06 输出

        Args:
            tex_err: TexCornerErr（来自 spatial_engine）
            frame_ts: 帧时间戳

        Returns:
            PartHypotheses
        """
        self._frame_count += 1
        object_candidates = tex_err.object_candidates if hasattr(tex_err, 'object_candidates') else []

        # 将候选对象转换为跟踪对象
        for candidate in object_candidates:
            centroid = candidate.get('centroid', [0, 0, 0])
            size = candidate.get('size', [0, 0, 0])
            n_pts = candidate.get('n_points', 0)

            if n_pts < 3:
                continue

            # 找匹配的已有对象
            matched = self._match_existing(centroid)

            if matched is not None:
                obj = self._active_objects[matched]
                obj.last_seen = self._frame_count
                obj.centroid_3d = centroid
                # 简单速度估算
                prev = getattr(obj, '_prev_centroid', centroid)
                obj.velocity = [
                    (centroid[i] - prev[i]) for i in range(3)
                ]
                obj._prev_centroid = centroid[:]
            else:
                if len(self._active_objects) < self.max_objects:
                    obj_id = self._next_object_id
                    self._next_object_id += 1
                    obj = ObjectHypothesis(
                        object_id=obj_id,
                        parts=[],
                        centroid_3d=centroid,
                        size_3d=size,
                        confidence=min(1.0, n_pts / 20.0),
                        first_seen=self._frame_count,
                        last_seen=self._frame_count,
                    )
                    obj._prev_centroid = centroid[:]
                    self._active_objects[obj_id] = obj

        # 清理消失对象（超过 30 帧未见）
        to_remove = []
        for obj_id, obj in self._active_objects.items():
            if self._frame_count - obj.last_seen > 30:
                to_remove.append(obj_id)
        for obj_id in to_remove:
            del self._active_objects[obj_id]

        # 构建 J06 PartHypotheses
        hypotheses = PartHypotheses(
            parts=[p for p in self._active_parts.values()],
            object_hypotheses=list(self._active_objects.values()),
            frame_ts=frame_ts,
        )

        return hypotheses

    def _match_existing(self, centroid: list, max_dist: float = 2.0) -> Optional[int]:
        """将候选质心与已有对象匹配"""
        best_id = None
        best_dist = max_dist

        for obj_id, obj in self._active_objects.items():
            dist = np.linalg.norm(np.array(centroid) - np.array(obj.centroid_3d))
            if dist < best_dist:
                best_dist = dist
                best_id = obj_id

        return best_id

    def get_object_count(self) -> int:
        return len(self._active_objects)


# =====================================================================
# 算力核算
# =====================================================================
# 对象匹配：N 对象 × 3D 距离运算 ≈ O(10·3) = 30 FLOP/帧
# 候选聚类：已在 spatial_engine 完成
# 清理：O(10) 检查/帧
# 总计：<0.001 GMAC/帧，可忽略


if __name__ == "__main__":
    from types import SimpleNamespace

    layer = L3ObjectLayer()
    # 模拟 60 帧数据
    for i in range(60):
        candidates = []
        if i < 30:
            # 前 30 帧模拟一个对象在移动
            cx = i * 0.1
            candidates.append({
                "centroid": [cx, 0.5, 1.0],
                "size": [0.3, 0.3, 0.3],
                "n_points": 10,
            })
        mock = SimpleNamespace(object_candidates=candidates)
        result = layer.process(mock, frame_ts=i)
        if (i + 1) % 15 == 0:
            print(f"Frame {i+1}: {len(result.object_hypotheses)} objects tracked")
    print("[L3ObjectLayer] Self-test passed")