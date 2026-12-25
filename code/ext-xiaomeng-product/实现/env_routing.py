# -*- coding: utf-8 -*-
"""
env_routing.py — 环境路由服务（J07/J08/J10/J14 接线）

章节：25.1 接线点总表、27.2 EnvAdapter 抽象世界模型
V8 修订：抽象空间表征路由（原体素硬编码改为按当前 EnvAdapter 路由）

接线点：
  J07  L2 → 当前 EnvAdapter 空间表征（SpatialObs）
  J08  空间表征 → 占据栅格/语义层（SpatialUpdate）
  J10  世界模型 → 各层皮层（TopDownPred）
  J14  exploration → 世界模型服务（FrontierReq）

认知链 7 模块依赖的"世界模型服务"落点：
  UI 场景图 / 2D 语义层 / 体素 / 连续空间路由
  体素仅 E2 门控分支（structured_constraints() 命中时启用）
"""

import time
from typing import Optional
from dataclasses import dataclass, field

from env_adapter import EnvAdapter, StateRepresentation, SpatialQueryResult


# =====================================================================
# J07-J14 数据结构（25.1 接线点字段级定义）
# =====================================================================

@dataclass
class SpatialObs:
    """J07 数据格式"""
    rep_type: str               # "ui_scene"|"voxel"|"occ_grid"|"2d_semantic"|"continuous"
    payload: dict               # 表征负载
    self_pose: dict = field(default_factory=dict)  # 自车位姿
    timestamp: float = 0.0


@dataclass
class SpatialUpdate:
    """J08 数据格式"""
    rep_type: str
    delta: dict
    ts: int


@dataclass
class TopDownPred:
    """J10 数据格式"""
    xhat_l: list = field(default_factory=list)   # 各层预测 [xhat_1, ..., xhat_5]
    generation_id: int = 0                        # 预测世代


@dataclass
class FrontierReq:
    """J14 数据格式"""
    known_unknown_boundary: list = field(default_factory=list)  # 已知-未知边界区域
    target_region: Optional[dict] = None          # 目标区域


# =====================================================================
# WorldModelService（26.3 世界模型抽象服务）
# =====================================================================

class WorldModelService:
    """
    世界模型服务（EnvAdapter 抽象服务，25.3 认知链 7 模块依赖落点）

    职责：
      - 管理多个环境适配器实例（按环境切换）
      - 按当前适配器类型路由空间表征查询（J07）
      - 分发空间表征更新（J08）
      - 产生顶层预测（J10，由 world_model_3d 输出、本服务路由）
      - 响应探索前沿请求（J14）
      - 提供抽象空间查询（供 language_engine 12.4.1 使用）
    """

    def __init__(self):
        self.adapters: dict[str, EnvAdapter] = {}   # 注册的适配器 {env_id: adapter}
        self.current_env: Optional[str] = None       # 当前环境 ID
        self._current_adapter: Optional[EnvAdapter] = None  # 当前适配器缓存

        # 接线点缓存
        self._spatial_cache: Optional[StateRepresentation] = None
        self._generation = 0

    # ---- 适配器管理 ----

    def register_adapter(self, env_id: str, adapter: EnvAdapter) -> bool:
        """
        注册环境适配器

        Args:
            env_id: 环境标识（如 "desktop", "game_voxel", "web"）
            adapter: EnvAdapter 实例
        """
        if env_id in self.adapters:
            return False
        self.adapters[env_id] = adapter
        return True

    def unregister_adapter(self, env_id: str) -> bool:
        """注销环境适配器"""
        if env_id not in self.adapters:
            return False
        if self.current_env == env_id:
            self.current_env = None
            self._current_adapter = None
        del self.adapters[env_id]
        return True

    def get_adapter(self, env_id: str) -> Optional[EnvAdapter]:
        """获取已注册的适配器"""
        return self.adapters.get(env_id, None)

    def set_current(self, env_id: str) -> bool:
        """
        切换当前环境

        Args:
            env_id: 目标环境标识

        Returns:
            切换是否成功
        """
        if env_id not in self.adapters:
            return False
        self.current_env = env_id
        self._current_adapter = self.adapters[env_id]
        self._spatial_cache = None
        self._generation += 1
        return True

    @property
    def current_adapter(self) -> Optional[EnvAdapter]:
        """获取当前适配器"""
        return self._current_adapter

    # ---- J07：空间表征查询 ----

    def query_spatial_representation(self) -> Optional[StateRepresentation]:
        """
        J07 接线：获取当前环境的空间表征

        Returns:
            StateRepresentation 或 None（无当前适配器或适配器未实现）
        """
        if self._current_adapter is None:
            return None

        try:
            sr = self._current_adapter.state_representation()
            self._spatial_cache = sr
            return sr
        except NotImplementedError:
            return None

    # ---- J08：空间表征更新 ----

    def update_spatial_representation(self) -> dict:
        """
        J08 接线：更新空间表征

        根据当前适配器类型返回更新摘要。

        Returns:
            SpatialUpdate 格式的 dict
        """
        if self._current_adapter is None:
            return {"rep_type": "none", "delta": {}, "ts": int(time.time() * 1000)}

        sr = self.query_spatial_representation()
        rep_type = sr.rep_type if sr else "unknown"

        return {
            "rep_type": rep_type,
            "delta": {
                "timestamp": time.time(),
                "adapter": self.current_env,
                "update_count": self._generation,
            },
            "ts": int(time.time() * 1000),
        }

    # ---- J10：顶层预测 ----

    def top_down_prediction(self) -> Optional[dict]:
        """
        J10 接线：产生顶层预测

        从世界模型（当前适配器的 state_representation）产生自上而下预测。
        体素分支返回体素地图预测，通用引擎返回占据栅格预测。

        Returns:
            TopDownPred 格式的 dict，或 None（无适配器）
        """
        if self._current_adapter is None:
            return None

        sr = self.query_spatial_representation()
        if sr is None:
            return None

        return {
            "xhat_l": [sr.payload.get("summary", {})],
            "generation_id": self._generation,
            "rep_type": sr.rep_type,
            "adapter": self.current_env,
        }

    # ---- J14：前沿请求 ----

    def frontier_request(self) -> dict:
        """
        J14 接线：探索前沿请求

        响应 exploration 模块的前沿请求，返回已知-未知边界。
        边界按当前适配器的空间表征类型定义。

        Returns:
            FrontierReq 格式的 dict
        """
        if self._current_adapter is None:
            return {
                "known_unknown_boundary": [],
                "target_region": None,
                "status": "no_adapter",
            }

        sr = self.query_spatial_representation()
        if sr is None:
            return {
                "known_unknown_boundary": [],
                "target_region": None,
                "status": "no_representation",
            }

        # 按 rep_type 返回不同的前沿定义
        rep_type = sr.rep_type
        boundary_info = []

        if rep_type == "voxel":
            # 体素地图的前沿 = 已探索体素的边界
            stats = sr.payload.get("summary", {})
            boundary_info = [{
                "type": "voxel_frontier",
                "active_voxels": stats.get("active_voxels", 0),
                "total_possible": stats.get("total_possible", 0),
            }]
        elif rep_type == "occ_grid":
            # 占据栅格的前沿 = log-odds 接近 0 的区域
            stats = sr.payload
            boundary_info = [{
                "type": "occ_grid_frontier",
                "explored_ratio": 1.0 - stats.get("occupied_ratio", 0),
            }]
        elif rep_type == "ui_scene":
            boundary_info = [{"type": "ui_scene_frontier"}]
        elif rep_type == "2d_semantic":
            boundary_info = [{"type": "semantic_frontier"}]
        elif rep_type == "continuous":
            boundary_info = [{"type": "continuous_frontier"}]

        return {
            "known_unknown_boundary": boundary_info,
            "target_region": {
                "rep_type": rep_type,
                "adapter": self.current_env,
            },
            "status": "ok",
            "generation": self._generation,
        }

    # ---- 抽象空间查询（供 language_engine 12.4.1） ----

    def spatial_query(self, landmark_id: str, rel: str = "",
                      options: Optional[dict] = None) -> Optional[SpatialQueryResult]:
        """
        抽象空间查询路由（12.4.1）

        将查询委托给当前适配器的 spatial_query() 实现。
        按当前表征类型路由：UI 场景图 / 2D 语义层 / 体素 / 连续空间

        Args:
            landmark_id: 参照物标识
            rel: 空间关系 (IN, ON, ABOVE, BESIDE, etc.)
            options: 额外选项 {dir, dist}

        Returns:
            SpatialQueryResult 或 None
        """
        if self._current_adapter is None:
            return None
        return self._current_adapter.spatial_query(landmark_id, rel, options)

    # ---- 状态与路由信息 ----

    def get_routing_info(self) -> dict:
        """获取当前路由信息（调试/面板用）"""
        sr = self.query_spatial_representation()
        return {
            "current_env": self.current_env,
            "registered_envs": list(self.adapters.keys()),
            "current_rep_type": sr.rep_type if sr else "none",
            "generation": self._generation,
            "has_adapter": self._current_adapter is not None,
        }

    def list_adapters(self) -> list[dict]:
        """列出所有注册的适配器信息"""
        result = []
        for env_id, adapter in self.adapters.items():
            info = {
                "env_id": env_id,
                "adapter_type": type(adapter).__name__,
                "current": env_id == self.current_env,
            }
            try:
                sr = adapter.state_representation()
                info["rep_type"] = sr.rep_type
            except (NotImplementedError, Exception):
                info["rep_type"] = "unspecified"
            result.append(info)
        return result