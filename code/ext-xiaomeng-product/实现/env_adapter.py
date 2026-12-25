# -*- coding: utf-8 -*-
"""
env_adapter.py — EnvAdapter 抽象世界模型（通用引擎）

章节：4.7 深度与空间引擎、27.2 环境适配器接口、B.14 EnvAdapter 接口扩展
V8 修订：state_representation() 抽象槽 + RANSAC/HUD 掩膜 + 默认通用引擎路径
接线：J07 SpatialObs / J08 SpatialUpdate / J10 TopDownPred / J14 FrontierReq

方案分级：
  A 级：单目运动恢复结构（SfM）+ RANSAC
  B 级：双目立体（z = f·B/d）
  C 级：RGB-D（直接读深度图）
  默认：通用引擎（4.7 SfM + 占据栅格 + 2D 语义层）
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Any
import numpy as np
import time


# =====================================================================
# 28.2 状态/世界模型槽数据结构
# =====================================================================

@dataclass
class StateRepresentation:
    """state_representation() 返回值 —— 当前环境的空间表征"""
    rep_type: str               # "ui_scene" | "voxel" | "occ_grid" | "2d_semantic" | "continuous"
    payload: dict               # 表征负载，按 rep_type 承载不同结构
    self_pose: dict = field(default_factory=dict)  # 自车位姿 {x,y,z, roll,pitch,yaw}
    timestamp: float = 0.0      # 时间戳（单调毫秒）


@dataclass
class SpatialQueryResult:
    """空间查询返回值（供 language_engine 12.4.1 使用）"""
    entity_id: str = ""
    position: tuple = (0.0, 0.0, 0.0)    # (x, y, z)
    confidence: float = 0.0
    spatial_rel: dict = field(default_factory=dict)  # 空间关系 {rel_type: target_id, ...}


@dataclass
class AssumptionResult:
    """假设自检结果（B.14 N.6.4）"""
    assumption_id: str
    passed: bool
    detail: str = ""


@dataclass
class RecalibResult:
    """重标定结果（B.14 N.6.4）"""
    success: bool
    new_params: dict = field(default_factory=dict)


# =====================================================================
# EnvAdapter 抽象基类（27.2 接口）
# =====================================================================

class EnvAdapter(ABC):
    """
    环境适配器抽象基类 —— 任何环境实现同一接口。

    必须项（任何环境都有）：
      observation()     — 观察流 → 统一观察格式
      actions()         — 动作空间声明
      context_signature() — 上下文签名（切换检测）

    可选项（有则加速，没有也能从零学）：
      state_representation() — 声明当前环境的空间表征（V8 新增）
      structured_constraints() — 结构化约束声明
      control_hint()    — 控制映射提示
      hud_hint()        — HUD 布局提示

    假设自检（B.14）：
      verify_assumptions() — 调用 AssumptionValidator
      recalibrate()    — 重标定
    """

    # ---- 必须项 ----

    @abstractmethod
    def observation(self) -> Any:
        """观察流 → 统一观察格式（屏幕帧/传感器读数）"""
        pass

    @abstractmethod
    def actions(self) -> list[dict]:
        """动作空间声明 [{name, params}]"""
        pass

    @abstractmethod
    def context_signature(self) -> dict:
        """上下文签名（用于切换检测）"""
        pass

    # ---- 可选项 ----

    def state_representation(self) -> StateRepresentation:
        """
        声明当前环境的空间表征 + 预测接口（V8 新增）。
        默认抛出 NotImplementedError —— 适配器可以不实现此槽。
        """
        raise NotImplementedError("state_representation() not implemented by this adapter")

    def structured_constraints(self) -> Optional[dict]:
        """
        结构化约束声明。
        返回 None = 未命中（使用通用引擎）；
        返回 dict = 命中的约束信息（体素尺寸/曼哈顿几何/UI 矩形性）。
        """
        return None

    def control_hint(self) -> Optional[dict]:
        """控制映射提示（键位表/操作说明），可选"""
        return None

    def hud_hint(self) -> Optional[dict]:
        """HUD 布局提示，可选"""
        return None

    # ---- 假设自检（B.14 N.6.4） ----

    def verify_assumptions(self) -> list[AssumptionResult]:
        """调用 AssumptionValidator 验证环境假设"""
        return []

    def recalibrate(self, assumption_id: str) -> RecalibResult:
        """重标定某项假设"""
        return RecalibResult(success=False, detail="not implemented")

    # ---- 工具方法 ----

    def spatial_query(self, landmark_id: str, rel: str = "",
                      options: Optional[dict] = None) -> Optional[SpatialQueryResult]:
        """
        抽象空间查询（V8 12.4.1）。
        由 language_engine 调用，路由到当前表征类型的具体查询。
        """
        try:
            sr = self.state_representation()
        except NotImplementedError:
            return None
        return self._route_spatial_query(sr.rep_type, landmark_id, rel, options)

    def _route_spatial_query(self, rep_type: str, landmark_id: str,
                             rel: str, options: Optional[dict]) -> Optional[SpatialQueryResult]:
        """按表征类型路由空间查询 —— 子类可覆盖"""
        return None


# =====================================================================
# 4.7 占据栅格（自我中心空间表征）
# =====================================================================

class OccupancyGrid:
    """
    占据栅格（自我中心空间表征）

    规格（4.7）：
      - 体素 10cm³，以自身为原点
      - log-odds 递推：l_t(m) = l_{t-1}(m) + log(p/(1-p)) - l_0
      - 截断到 [-10, +10] 防饱和
      - 射线穿过的体素更新为"空闲"（p=0.3），末端体素更新为"占据"（p=0.9）

    体素版（4.10）：1m 格（单位方块），球形域 R=32m ≈ 13.7MB + LRU
    """

    def __init__(self, resolution: float = 0.1,  # 10cm 默认
                 half_size: int = 100,            # 半边长（格数）
                 log_odds_clip: float = 10.0):
        """
        Args:
            resolution: 体素分辨率（米/格），默认 0.1（10cm）
            half_size: 栅格半边长（格数），栅格为 (2*half_size+1)³
            log_odds_clip: log-odds 截断值
        """
        self.resolution = resolution
        self.half_size = half_size
        self.log_odds_clip = log_odds_clip

        # log-odds 栅格（以自我为中心）
        size = 2 * half_size + 1
        self.log_odds = np.zeros((size, size, size), dtype=np.float32)
        self.l0 = 0.0  # 先验 log-odds

        # 时间戳（LRU 用）
        self.last_updated = np.zeros((size, size, size), dtype=np.float32)
        self._tick = 0.0

    def _world_to_grid(self, x: float, y: float, z: float) -> tuple:
        """世界坐标 → 栅格坐标（以自我中心）"""
        gx = int(round(x / self.resolution)) + self.half_size
        gy = int(round(y / self.resolution)) + self.half_size
        gz = int(round(z / self.resolution)) + self.half_size
        return gx, gy, gz

    def _grid_to_world(self, gx: int, gy: int, gz: int) -> tuple:
        """栅格坐标 → 世界坐标"""
        x = (gx - self.half_size) * self.resolution
        y = (gy - self.half_size) * self.resolution
        z = (gz - self.half_size) * self.resolution
        return x, y, z

    def in_bounds(self, gx: int, gy: int, gz: int) -> bool:
        """检查栅格坐标是否在界内"""
        size = 2 * self.half_size + 1
        return (0 <= gx < size) and (0 <= gy < size) and (0 <= gz < size)

    def update_ray(self, origin: tuple, endpoint: tuple,
                   p_occ: float = 0.9, p_free: float = 0.3):
        """
        更新一条射线的占据信息（4.7）

        Args:
            origin: 射线起点 (x, y, z)
            endpoint: 射线终点（末端体素）(x, y, z)
            p_occ: 末端体素占据概率，默认 0.9
            p_free: 穿过体素空闲概率，默认 0.3
        """
        self._tick += 1.0

        # 计算 log-odds 增量
        l_occ = np.log(p_occ / (1.0 - p_occ))
        l_free = np.log(p_free / (1.0 - p_free))

        # 末端体素
        ex, ey, ez = endpoint
        gx_end, gy_end, gz_end = self._world_to_grid(ex, ey, ez)
        if self.in_bounds(gx_end, gy_end, gz_end):
            self.log_odds[gx_end, gy_end, gz_end] += l_occ - self.l0
            self.last_updated[gx_end, gy_end, gz_end] = self._tick

        # 射线穿过体素（Bresenham 3D 简化版）
        ox, oy, oz = origin
        gx0, gy0, gz0 = self._world_to_grid(ox, oy, oz)
        for gx, gy, gz in self._bresenham_3d(gx0, gy0, gz0, gx_end, gy_end, gz_end):
            if not self.in_bounds(gx, gy, gz):
                continue
            # 跳过末端体素（已单独处理）
            if (gx, gy, gz) == (gx_end, gy_end, gz_end):
                continue
            self.log_odds[gx, gy, gz] += l_free - self.l0
            self.last_updated[gx, gy, gz] = self._tick

        # 截断防饱和
        self.log_odds = np.clip(self.log_odds, -self.log_odds_clip, self.log_odds_clip)

    @staticmethod
    def _bresenham_3d(x0, y0, z0, x1, y1, z1):
        """3D Bresenham 射线穿过体素"""
        points = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        dz = abs(z1 - z0)
        sx = 1 if x1 > x0 else -1
        sy = 1 if y1 > y0 else -1
        sz = 1 if z1 > z0 else -1

        if dx >= dy and dx >= dz:
            p1 = 2 * dy - dx
            p2 = 2 * dz - dx
            x, y, z = x0, y0, z0
            while x != x1:
                points.append((x, y, z))
                x += sx
                if p1 >= 0:
                    y += sy
                    p1 -= 2 * dx
                if p2 >= 0:
                    z += sz
                    p2 -= 2 * dx
                p1 += 2 * dy
                p2 += 2 * dz
        elif dy >= dx and dy >= dz:
            p1 = 2 * dx - dy
            p2 = 2 * dz - dy
            x, y, z = x0, y0, z0
            while y != y1:
                points.append((x, y, z))
                y += sy
                if p1 >= 0:
                    x += sx
                    p1 -= 2 * dy
                if p2 >= 0:
                    z += sz
                    p2 -= 2 * dy
                p1 += 2 * dx
                p2 += 2 * dz
        else:
            p1 = 2 * dy - dz
            p2 = 2 * dx - dz
            x, y, z = x0, y0, z0
            while z != z1:
                points.append((x, y, z))
                z += sz
                if p1 >= 0:
                    y += sy
                    p1 -= 2 * dz
                if p2 >= 0:
                    x += sx
                    p2 -= 2 * dz
                p1 += 2 * dy
                p2 += 2 * dx

        points.append((x1, y1, z1))
        return points

    def get_occupancy_prob(self, x: float, y: float, z: float) -> float:
        """获取某点的占据概率 P(occ) = 1 - 1/(1+exp(l))"""
        gx, gy, gz = self._world_to_grid(x, y, z)
        if not self.in_bounds(gx, gy, gz):
            return 0.5  # 未知
        l = self.log_odds[gx, gy, gz]
        return 1.0 - 1.0 / (1.0 + np.exp(l))

    def get_state(self) -> dict:
        """获取当前状态摘要（用于 J08 SpatialUpdate）"""
        size = 2 * self.half_size + 1
        return {
            "resolution": self.resolution,
            "half_size": self.half_size,
            "grid_shape": (size, size, size),
            "occupied_ratio": float((self.log_odds > 0).sum() / max(self.log_odds.size, 1)),
            "mean_log_odds": float(self.log_odds.mean()),
            "max_log_odds": float(self.log_odds.max()),
            "min_log_odds": float(self.log_odds.min()),
        }

    def to_state_representation(self) -> StateRepresentation:
        """导出为 state_representation() 格式"""
        return StateRepresentation(
            rep_type="occ_grid",
            payload=self.get_state(),
            self_pose={},
            timestamp=time.time()
        )


# =====================================================================
# HUD 掩膜工具（4.7 V8 修订）
# =====================================================================

def create_hud_mask(frame_width: int, frame_height: int,
                    hud_regions: Optional[list[dict]] = None) -> np.ndarray:
    """
    创建 HUD 区域掩膜（排除 HUD 区域的像素不参与特征匹配）

    Args:
        frame_width: 画面宽度（像素）
        frame_height: 画面高度（像素）
        hud_regions: HUD 区域列表 [{x, y, w, h, label?}]
                     默认：底部 15% + 顶部 8% + 左右边 5%

    Returns:
        mask: bool 数组 (H, W)，True = 有效特征区域，False = HUD
    """
    mask = np.ones((frame_height, frame_width), dtype=bool)

    if hud_regions is None:
        # 默认 HUD 区域：
        # 底部 15%（血条/技能栏）
        hud_bottom = int(frame_height * 0.85)
        mask[hud_bottom:, :] = False
        # 顶部 8%（标题/状态栏）
        hud_top = int(frame_height * 0.08)
        mask[:hud_top, :] = False
        # 左右边 5%（小地图/任务栏）
        hud_left = int(frame_width * 0.05)
        hud_right = int(frame_width * 0.95)
        mask[:, :hud_left] = False
        mask[:, hud_right:] = False
    else:
        for region in hud_regions:
            x, y, w, h = region["x"], region["y"], region["w"], region["h"]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(frame_width, x + w), min(frame_height, y + h)
            mask[y1:y2, x1:x2] = False

    return mask


def apply_hud_mask(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    从特征点集中排除 HUD 区域内的点

    Args:
        points: 特征点坐标 (N, 2) 格式 [x, y]
        mask: HUD 掩膜 (H, W)，True=有效

    Returns:
        filtered_points: 排除 HUD 后的特征点
    """
    if len(points) == 0:
        return points

    valid = np.array([
        (0 <= int(round(p[1])) < mask.shape[0] and
         0 <= int(round(p[0])) < mask.shape[1] and
         mask[int(round(p[1])), int(round(p[0]))])
        for p in points
    ])
    return points[valid]


# =====================================================================
# 4.7 A 级：单目运动恢复结构（SfM）
# =====================================================================

class MonocularSfM(EnvAdapter):
    """
    A 级方案：单目运动恢复结构（SfM）
    光流跟踪特征点 → 八点法求本质矩阵 E → 分解 E = [t]×R → 三角化

    使用 existing spatial_engine 中的 eight_point_ransac / decompose_E / triangulate 函数。
    """

    def __init__(self, K: Optional[np.ndarray] = None):
        self.K = K if K is not None else np.eye(3)  # 内参矩阵
        self.occ_grid = OccupancyGrid(resolution=0.1, half_size=100)
        self._last_frame = None
        self._features_prev = None

        # 空间表征摘要
        self._rep_cache: Optional[StateRepresentation] = None

    # ---- EnvAdapter 必须项 ----

    def observation(self):
        """观察流（占位：返回空帧，实际从 capture_service 接入）"""
        return {"type": "screen", "frame": None, "timestamp": time.time()}

    def actions(self) -> list[dict]:
        """动作空间声明（占位）"""
        return [
            {"name": "move_forward", "params": {"speed": [0.0, 5.0]}},
            {"name": "move_backward", "params": {"speed": [0.0, 5.0]}},
            {"name": "turn_left", "params": {"angle": [0.0, 180.0]}},
            {"name": "turn_right", "params": {"angle": [0.0, 180.0]}},
        ]

    def context_signature(self) -> dict:
        return {"adapter": "monocular_sfm", "version": "1.0"}

    # ---- state_representation ----

    def state_representation(self) -> StateRepresentation:
        if self._rep_cache is None:
            self._rep_cache = self.occ_grid.to_state_representation()
            self._rep_cache.rep_type = "occ_grid"
        return self._rep_cache

    # ---- 空间引擎方法 ----

    def process_stereo(self, pts1: np.ndarray, pts2: np.ndarray) -> dict:
        """
        处理两帧特征匹配 → 深度/位姿

        Args:
            pts1: 前一帧特征点 (N, 2)
            pts2: 当前帧特征点 (N, 2)

        Returns:
            result: {R, t, depth_map, inliers, error}
        """
        # 1. 八点法 + RANSAC 求本质矩阵
        from spatial_engine import eight_point_ransac, decompose_E

        E, mask, n_inliers = eight_point_ransac(pts1, pts2, self.K)

        # 2. 分解 E → R, t
        R, t = decompose_E(E, pts1[mask], pts2[mask], self.K)

        return {
            "R": R,
            "t": t,
            "E": E,
            "inliers": n_inliers,
            "total_points": len(pts1),
            "inlier_ratio": n_inliers / max(len(pts1), 1),
        }

    def update_occupancy(self, depth_points: np.ndarray,
                         self_pose: dict) -> None:
        """
        用三角化得到的深度点更新占据栅格

        Args:
            depth_points: 三维点集 (M, 3)
            self_pose: 自车位姿 {x, y, z}
        """
        origin = (self_pose.get("x", 0.0),
                  self_pose.get("y", 0.0),
                  self_pose.get("z", 0.0))

        for pt in depth_points:
            endpoint = (float(pt[0]), float(pt[1]), float(pt[2]))
            self.occ_grid.update_ray(origin, endpoint)

        # 刷新缓存
        self._rep_cache = self.occ_grid.to_state_representation()


# =====================================================================
# 4.7 B 级：双目立体
# =====================================================================

class BinocularStereo(EnvAdapter):
    """
    B 级方案：双目立体
    深度 z = f·B/d（f 焦距像素、B 基线、d 视差）
    视差求解：块匹配 SAD + 半全局匹配 SGM
    """

    def __init__(self, f: float = 500.0, baseline: float = 0.1):
        self.f = f                    # 焦距（像素）
        self.B = baseline             # 基线（米）
        self.occ_grid = OccupancyGrid(resolution=0.1, half_size=100)
        self._rep_cache: Optional[StateRepresentation] = None

    # ---- EnvAdapter 必须项 ----

    def observation(self):
        return {"type": "stereo_pair", "left": None, "right": None,
                "timestamp": time.time()}

    def actions(self) -> list[dict]:
        return MonocularSfM().actions()  # 共享动作空间

    def context_signature(self) -> dict:
        return {"adapter": "binocular_stereo", "version": "1.0"}

    # ---- state_representation ----

    def state_representation(self) -> StateRepresentation:
        if self._rep_cache is None:
            self._rep_cache = self.occ_grid.to_state_representation()
            self._rep_cache.rep_type = "occ_grid"
        return self._rep_cache

    # ---- 立体匹配 ----

    def compute_disparity(self, left_img: np.ndarray,
                          right_img: np.ndarray,
                          block_size: int = 7,
                          max_disparity: int = 128) -> np.ndarray:
        """
        块匹配 SAD 计算视差图

        Args:
            left_img: 左图 (H, W)
            right_img: 右图 (H, W)
            block_size: 匹配块大小
            max_disparity: 最大视差搜索范围

        Returns:
            disparity_map: 视差图 (H, W)
        """
        H, W = left_img.shape
        half_b = block_size // 2
        disparity = np.zeros((H, W), dtype=np.float32)

        for y in range(half_b, H - half_b):
            for x in range(half_b + max_disparity, W - half_b):
                # 左图块
                left_block = left_img[y - half_b:y + half_b + 1,
                                      x - half_b:x + half_b + 1]

                best_d = 0
                best_cost = float('inf')

                # 在右图中搜索（水平方向）
                for d in range(max_disparity):
                    right_x = x - d
                    if right_x < half_b:
                        break
                    right_block = right_img[y - half_b:y + half_b + 1,
                                            right_x - half_b:right_x + half_b + 1]

                    # SAD
                    cost = np.sum(np.abs(left_block.astype(np.float32)
                                         - right_block.astype(np.float32)))
                    if cost < best_cost:
                        best_cost = cost
                        best_d = d

                disparity[y, x] = best_d

        return disparity

    def disparity_to_depth(self, disparity_map: np.ndarray) -> np.ndarray:
        """
        视差图 → 深度图
        z = f·B/d
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = np.where(disparity_map > 0,
                             self.f * self.B / disparity_map, 0.0)
        return depth

    def update_from_depth(self, depth_map: np.ndarray,
                          self_pose: dict) -> None:
        """用深度图更新占据栅格"""
        H, W = depth_map.shape
        origin = (self_pose.get("x", 0.0),
                  self_pose.get("y", 0.0),
                  self_pose.get("z", 0.0))

        # 每隔若干像素采样更新
        step = max(1, min(H, W) // 50)
        for y in range(0, H, step):
            for x in range(0, W, step):
                d = depth_map[y, x]
                if d > 0:
                    # 像素 → 三维点（假设针孔模型）
                    endpoint = (float(x) * d / self.f,
                                float(y) * d / self.f,
                                float(d))
                    self.occ_grid.update_ray(origin, endpoint)

        self._rep_cache = self.occ_grid.to_state_representation()


# =====================================================================
# 4.7 C 级：RGB-D
# =====================================================================

class RGBD(EnvAdapter):
    """
    C 级方案：RGB-D 直接读深度图
    同一融合管线
    """

    def __init__(self, f: float = 500.0):
        self.f = f
        self.occ_grid = OccupancyGrid(resolution=0.1, half_size=100)
        self._rep_cache: Optional[StateRepresentation] = None

    # ---- EnvAdapter 必须项 ----

    def observation(self):
        return {"type": "rgbd", "rgb": None, "depth": None,
                "timestamp": time.time()}

    def actions(self) -> list[dict]:
        return MonocularSfM().actions()

    def context_signature(self) -> dict:
        return {"adapter": "rgbd", "version": "1.0"}

    # ---- state_representation ----

    def state_representation(self) -> StateRepresentation:
        if self._rep_cache is None:
            self._rep_cache = self.occ_grid.to_state_representation()
            self._rep_cache.rep_type = "occ_grid"
        return self._rep_cache

    def update_from_sensor(self, depth_map: np.ndarray,
                           rgb: Optional[np.ndarray] = None,
                           self_pose: Optional[dict] = None) -> None:
        """从 RGB-D 传感器更新占据栅格"""
        H, W = depth_map.shape
        origin = (0.0, 0.0, 0.0)
        if self_pose:
            origin = (self_pose.get("x", 0.0),
                      self_pose.get("y", 0.0),
                      self_pose.get("z", 0.0))

        step = max(1, min(H, W) // 50)
        for y in range(0, H, step):
            for x in range(0, W, step):
                d = float(depth_map[y, x])
                if d > 0 and np.isfinite(d):
                    endpoint = (float(x) * d / self.f,
                                float(y) * d / self.f,
                                d)
                    self.occ_grid.update_ray(origin, endpoint)

        self._rep_cache = self.occ_grid.to_state_representation()


# =====================================================================
# 通用引擎工厂（4.7 默认路径）
# =====================================================================

def create_general_engine(engine_type: str = "monocular",
                          **kwargs) -> EnvAdapter:
    """
    创建通用引擎实例（4.7 默认路径）

    Args:
        engine_type: "monocular" | "stereo" | "rgbd" | "auto"
        **kwargs: 传递给具体引擎的额外参数（如 K, f, baseline）

    Returns:
        EnvAdapter 实例

    Raises:
        ValueError: 未知 engine_type
    """
    if engine_type == "monocular":
        K = kwargs.get("K", None)
        return MonocularSfM(K=K)
    elif engine_type == "stereo":
        f = kwargs.get("f", 500.0)
        baseline = kwargs.get("baseline", 0.1)
        return BinocularStereo(f=f, baseline=baseline)
    elif engine_type == "rgbd":
        f = kwargs.get("f", 500.0)
        return RGBD(f=f)
    elif engine_type == "auto":
        # 自动检测：优先使用深度传感器，其次双目，最后单目
        # （占位：默认单目）
        return MonocularSfM()
    else:
        raise ValueError(f"Unknown engine_type: {engine_type}")