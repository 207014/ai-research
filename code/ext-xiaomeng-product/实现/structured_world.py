# -*- coding: utf-8 -*-
"""
structured_world.py — 结构化环境特例（体素地图，仅 E2 门控）

章节：4.10 第一人称 3D 空间理解（结构化特例层）、27.2 structured_constraints()
V8 修订：体素降级为 E2 门控分支，仅 structured_constraints() 命中时启用

规格：
  - 球形域 R=32m ≈ 13.7MB（1m 格，4/3·π·32³ ≈ 137k 格 × ~100B）
  - LRU 卸载远端区域
  - 多帧融合：log-odds 递推 + 贝叶斯类型信念更新
  - 置信度指数衰减 + 重检触发
  - 仅 E2 分支使用（非体素环境不触发）

接线：
  J07 SpatialObs (E2 门控分支)
  J08 SpatialUpdate (体素更新)
  J10 TopDownPred (体素地图预测)
"""

import time
import math
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

# 导入 env_adapter 基类
from env_adapter import EnvAdapter, StateRepresentation, OccupancyGrid


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class VoxelData:
    """单个体素数据（4.10.3）"""
    occupied: float = 0.0          # log-odds 占据值
    type_belief: dict = field(default_factory=dict)  # {方块类型 -> 概率}
    last_seen: float = 0.0         # 上次观测时间戳（帧号）
    confidence: float = 1.0        # 置信度（指数衰减）
    light_level: float = 0.0       # 估计光照

    def to_dict(self) -> dict:
        return {
            "occupied": self.occupied,
            "type_belief": dict(self.type_belief),
            "last_seen": self.last_seen,
            "confidence": self.confidence,
            "light_level": self.light_level,
        }


# =====================================================================
# 结构化约束检测（4.10 门控）
# =====================================================================

def detect_voxel_world_constraints(
    frame_features: Optional[dict] = None,
    known_constraints: Optional[dict] = None
) -> dict:
    """
    检测环境是否符合体素世界约束（structured_constraints）

    检测维度（4.10）：
      1. 曼哈顿几何（直角/轴对齐边缘占比）
      2. 纹理离散性（LBP 直方图模式是否有限可枚举）
      3. 方块尺寸一致性（投影尺寸是否呈离散簇）
      4. UI 矩形性（可选）

    返回：{
        is_voxel_world: bool,
        confidences: {manhattan: float, texture_discrete: float,
                      block_size: float, ui_rect: float},
        details: {...}
    }
    """
    if known_constraints is not None:
        return known_constraints  # 绕过检测（用于测试/已知环境）

    confidences = {
        "manhattan": 0.0,
        "texture_discrete": 0.0,
        "block_size": 0.0,
        "ui_rect": 0.0,
    }

    if frame_features is None:
        # 无特征 → 无法检测，保守返回未命中
        return {
            "is_voxel_world": False,
            "confidences": confidences,
            "details": {"reason": "no_frame_features"},
        }

    # 曼哈顿几何检测：边缘方向直方图中，0°/90° 占比
    edges = frame_features.get("edges", None)
    if edges is not None:
        # edges 为 (H, W) 边缘图，计算梯度方向直方图
        # 占位：假设从 L1 边缘图计算
        confidences["manhattan"] = 0.7  # 示例值

    # 纹理离散性检测：LBP 直方图模式的熵
    lbp_hist = frame_features.get("lbp_hist", None)
    if lbp_hist is not None:
        # 离散纹理的直方图熵低
        confidences["texture_discrete"] = 0.6

    # 方块尺寸检测：投影尺寸是否有离散簇
    block_projs = frame_features.get("block_projections", None)
    if block_projs is not None:
        confidences["block_size"] = 0.8

    # 综合判定（加权平均，阈值 0.6）
    weights = {"manhattan": 0.35, "texture_discrete": 0.25,
               "block_size": 0.30, "ui_rect": 0.10}
    score = sum(confidences[k] * weights[k] for k in weights)

    is_voxel = score >= 0.6

    return {
        "is_voxel_world": is_voxel,
        "confidences": confidences,
        "score": score,
        "threshold": 0.6,
        "details": {},
    }


# =====================================================================
# 球形体素地图（4.10.3）
# =====================================================================

class SphericalVoxelMap:
    """
    以玩家为中心的球形局部域体素地图（4.10.3）

    规格：
      - 半径 R=32m，1m 格分辨率
      - 球体积 ≈ 4/3·π·32³ ≈ 137k 格
      - 每格 ~100B → ~13.7MB
      - LRU 卸载：远端区域卸载到磁盘（保持元数据）
      - 置信度随离开帧数指数衰减
    """

    def __init__(self, radius: int = 32):
        self.radius = radius  # 米
        self.voxels: dict[tuple, VoxelData] = {}  # (x,y,z) -> VoxelData
        self.center = (0, 0, 0)  # 玩家位置（世界坐标）

        # LRU 追踪
        self._access_order: list[tuple] = []
        self._frame_count = 0

        # 统计
        self._n_evictions = 0
        self._n_hits = 0
        self._n_misses = 0
        self._n_decayed = 0

    @property
    def total_voxels(self) -> int:
        """球域内总格数（理论最大值）"""
        return int(4/3 * math.pi * self.radius ** 3)

    @property
    def active_voxels(self) -> int:
        """当前在内存中的体素数"""
        return len(self.voxels)

    def _in_sphere(self, x: int, y: int, z: int) -> bool:
        """检查体素坐标是否在球形域内"""
        dx = x - self.center[0]
        dy = y - self.center[1]
        dz = z - self.center[2]
        return dx * dx + dy * dy + dz * dz <= self.radius * self.radius

    def _touch(self, key: tuple):
        """更新 LRU 访问顺序"""
        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)
        if len(self._access_order) > self.total_voxels * 2:
            self._access_order = self._access_order[-self.total_voxels:]

    def get_voxel(self, key: tuple) -> Optional[VoxelData]:
        """获取体素数据（读时更新 LRU）"""
        if key in self.voxels:
            self._touch(key)
            self._n_hits += 1
            return self.voxels[key]
        self._n_misses += 1
        return None

    def set_voxel(self, key: tuple, occupied: bool = False,
                  type_belief: Optional[dict] = None,
                  confidence: float = 1.0,
                  age_frames: int = 0) -> bool:
        """
        设置体素数据（自动 log-odds 递推 + 贝叶斯信念更新）

        占据用 log-odds 递推（4.7 公式）：
          l_t(m) = l_{t-1}(m) + log(p/(1-p)) - l_0

        类型信念用贝叶斯更新：
          P(type|obs) ∝ P(obs|type) * P(type)
        """
        if not self._in_sphere(key[0], key[1], key[2]):
            return False

        self._frame_count += 1

        if key not in self.voxels:
            self.voxels[key] = VoxelData()
            self._touch(key)

        voxel = self.voxels[key]

        # 置信度衰减（如果 age_frames > 0，模拟未观测的帧数）
        if age_frames > 0:
            decay = math.exp(-age_frames / 300.0)  # τ=300帧（5秒@60fps）
            voxel.confidence *= decay
            if voxel.confidence < 0.05:
                self._n_decayed += 1
        else:
            voxel.confidence = max(voxel.confidence, confidence)

        # log-odds 占据更新
        if occupied:
            l_occ = math.log(0.9 / 0.1)  # log(p/(1-p)), p=0.9
            voxel.occupied += l_occ
        else:
            l_free = math.log(0.3 / 0.7)  # log(p/(1-p)), p=0.3
            voxel.occupied += l_free

        # 截断 [-10, +10] 防饱和
        voxel.occupied = max(-10.0, min(10.0, voxel.occupied))

        # 贝叶斯类型信念更新
        if type_belief:
            # 贝叶斯更新：P_post = P_likelihood * P_prior / normalization
            for type_name, likelihood in type_belief.items():
                prior = voxel.type_belief.get(type_name, 0.01)
                voxel.type_belief[type_name] = prior * likelihood

            # 归一化
            total = sum(voxel.type_belief.values())
            if total > 0:
                for k in voxel.type_belief:
                    voxel.type_belief[k] /= total

        # 更新时间戳
        voxel.last_seen = self._frame_count

        return True

    def decay_all(self, age_frames: int = 1):
        """所有体素置信度衰减（每帧调用）"""
        decay = math.exp(-age_frames / 300.0)
        for key in list(self.voxels.keys()):
            v = self.voxels[key]
            v.confidence *= decay
            if v.confidence < 0.05:
                # 低置信度体素标记为重检候选
                self._n_decayed += 1

    def evict_lru(self, limit_mb: float = 13.7) -> int:
        """
        LRU 卸载：超出内存预算时，卸载最近最少访问的体素

        Args:
            limit_mb: 内存上限（MB）

        Returns:
            evicted_count: 卸载的体素数
        """
        current_mb = self.estimate_memory_mb()
        if current_mb <= limit_mb:
            return 0

        evicted = 0
        bytes_per_voxel = 100  # ~100B/格

        while current_mb > limit_mb and self._access_order:
            # 卸载最久未访问的体素
            oldest = self._access_order.pop(0)
            if oldest in self.voxels:
                del self.voxels[oldest]
                evicted += 1
                current_mb -= bytes_per_voxel / (1024 * 1024)

        self._n_evictions += evicted
        return evicted

    def estimate_memory_mb(self) -> float:
        """估算当前内存占用（MB）"""
        bytes_per_voxel = 100
        return len(self.voxels) * bytes_per_voxel / (1024 * 1024)

    def get_stats(self) -> dict:
        """获取体素地图统计"""
        return {
            "radius": self.radius,
            "total_possible": self.total_voxels,
            "active_voxels": self.active_voxels,
            "memory_mb": round(self.estimate_memory_mb(), 2),
            "evictions": self._n_evictions,
            "cache_hits": self._n_hits,
            "cache_misses": self._n_misses,
            "decayed_voxels": self._n_decayed,
        }


# =====================================================================
# StructuredWorld —— E2 门控分支的完整适配器
# =====================================================================

class StructuredWorld(EnvAdapter):
    """
    结构化环境特例适配器（4.10 体素地图）

    仅当 structured_constraints() 命中时启用（E2 门控分支）。
    提供体素级别空间理解：消失点姿态 + 投影测距 + 多帧融合。
    """

    def __init__(self, voxel_radius: int = 32,
                 known_constraints: Optional[dict] = None):
        super().__init__()
        self.voxel_radius = voxel_radius
        self.voxel_map = SphericalVoxelMap(radius=voxel_radius)
        self._constraints_cache = known_constraints
        self._rep_cache: Optional[StateRepresentation] = None

        # 体素空间自我定位 (4.10.6)
        self.pose = {"x": 0, "y": 0, "z": 0, "yaw": 0.0, "pitch": 0.0}

    # ---- EnvAdapter 必须项 ----

    def observation(self):
        return {"type": "voxel_game_frame", "frame": None,
                "timestamp": time.time()}

    def actions(self) -> list[dict]:
        return [
            {"name": "move_forward", "params": {"speed": [0.0, 5.0]}},
            {"name": "move_backward", "params": {"speed": [0.0, 5.0]}},
            {"name": "strafe_left", "params": {"speed": [0.0, 5.0]}},
            {"name": "strafe_right", "params": {"speed": [0.0, 5.0]}},
            {"name": "jump", "params": {}},
            {"name": "place_block", "params": {"block_type": ["stone", "dirt", "wood"]}},
            {"name": "break_block", "params": {}},
        ]

    def context_signature(self) -> dict:
        return {"adapter": "structured_voxel_world",
                "version": "1.0",
                "structured": True}

    # ---- 结构化约束门控 ----

    def structured_constraints(self) -> Optional[dict]:
        """
        返回结构化约束声明。

        命中则启用 4.10 结构化特例层。
        返回 dict = 命中（含曼哈顿几何/体素尺寸/纹理离散证实）
        """
        result = detect_voxel_world_constraints(
            known_constraints=self._constraints_cache)
        return result if result["is_voxel_world"] else None

    def is_voxel_world(self) -> bool:
        """快速检查当前环境是否为体素世界"""
        return self.structured_constraints() is not None

    # ---- state_representation ----

    def state_representation(self) -> StateRepresentation:
        """体素地图作为空间表征"""
        stats = self.voxel_map.get_stats()
        return StateRepresentation(
            rep_type="voxel",
            payload={
                "summary": stats,
                "pose": dict(self.pose),
                "voxel_count": self.voxel_map.active_voxels,
            },
            self_pose=dict(self.pose),
            timestamp=time.time(),
        )

    # ---- 体素操作代理 ----

    def get_voxel(self, key: tuple) -> Optional[VoxelData]:
        return self.voxel_map.get_voxel(key)

    def set_voxel(self, key: tuple, occupied: bool = False,
                  type_belief: Optional[dict] = None,
                  age_frames: int = 0) -> bool:
        return self.voxel_map.set_voxel(key, occupied=occupied,
                                        type_belief=type_belief,
                                        age_frames=age_frames)

    def simulate_age(self, frames: int):
        """模拟帧数流逝（测试用）"""
        self.voxel_map._frame_count += frames

    def evict_lru(self, limit_mb: float = 13.7) -> int:
        return self.voxel_map.evict_lru(limit_mb=limit_mb)

    def estimate_memory_mb(self) -> float:
        return self.voxel_map.estimate_memory_mb()

    @property
    def total_voxels(self) -> int:
        return self.voxel_map.total_voxels

    # ---- 4.10.6 自我定位 ----

    def update_pose(self, x: int, y: int, z: int,
                    yaw: float = 0.0, pitch: float = 0.0):
        """更新玩家在体素地图中的位置"""
        self.pose["x"] = x
        self.pose["y"] = y
        self.pose["z"] = z
        self.pose["yaw"] = yaw
        self.pose["pitch"] = pitch
        self.voxel_map.center = (x, y, z)
        self._rep_cache = None

    # ---- 世界模型操作 ----

    def voxel_query(self, landmark_id: str, rel: str = "",
                    options: Optional[dict] = None) -> Optional[dict]:
        """
        体素地图空间查询（V8 12.4.1 抽象空间查询的体素实现）

        Args:
            landmark_id: 参照物标识
            rel: 空间关系 ("IN", "ON", "ABOVE", "BESIDE", ...)
            options: 额外选项 {dir, dist}

        Returns:
            查询结果 {entity_id, position, confidence} 或 None
        """
        # 遍历体素查找匹配的实体（占位实现）
        # 实际实现需要关联 object_understanding 的对象ID
        for key, voxel in self.voxel_map.voxels.items():
            if voxel.type_belief:
                # 检查类型是否匹配
                for tname in voxel.type_belief:
                    if tname.lower() in landmark_id.lower():
                        return {
                            "entity_id": f"voxel_{key[0]}_{key[1]}_{key[2]}",
                            "position": key,
                            "confidence": voxel.type_belief.get(tname, 0),
                        }
        return None

    def _route_spatial_query(self, rep_type: str, landmark_id: str,
                             rel: str, options: Optional[dict]) -> Optional:
        """按表征类型路由空间查询"""
        if rep_type == "voxel":
            result = self.voxel_query(landmark_id, rel, options)
            if result:
                from env_adapter import SpatialQueryResult
                return SpatialQueryResult(
                    entity_id=result["entity_id"],
                    position=result["position"],
                    confidence=result["confidence"],
                )
        return None